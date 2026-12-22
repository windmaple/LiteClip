import Foundation

public struct PipelineResult: Codable, Sendable {
    public let metadata: VideoMetadata
    public let transcript: TranscriptResult
    public let clips: [ViralClipCandidate]
    public let gemmaBackend: HardwareBackend
    public let visionBackend: HardwareBackend?
    public let totalElapsedSeconds: Double

    public init(
        metadata: VideoMetadata,
        transcript: TranscriptResult,
        clips: [ViralClipCandidate],
        gemmaBackend: HardwareBackend,
        visionBackend: HardwareBackend?,
        totalElapsedSeconds: Double
    ) {
        self.metadata = metadata
        self.transcript = transcript
        self.clips = clips
        self.gemmaBackend = gemmaBackend
        self.visionBackend = visionBackend
        self.totalElapsedSeconds = totalElapsedSeconds
    }
}

/// Orchestrates the complete on-device LiteClip pipeline:
/// 1. Qwen3-ASR 0.6B (`MediaPipeTasksAudio.AudioTranscriber`, Metal GPU) -> timed transcript + word alignment
/// 2. Gemma 4 31B (`LiteRTLM` Swift SDK via `liteclip-llm`, Metal GPU + MTP) -> viral clip discovery & scoring
/// 3. RF-DETR Nano 320 (`MediaPipeTasksVision.ObjectDetector`, ANE / `.npu`) -> 9:16 active-speaker reframing
/// 4. Hardware VideoToolbox + CoreImage -> finished 9:16 short videos with dynamic word-by-word subtitles
public final class LiteClipPipeline: @unchecked Sendable {
    public let asrEngine = Qwen3ASREngine()
    public let gemmaAnalyzer = Gemma4ClipAnalyzer()
    public let reframer = RFDETRReframer()

    public init() {}

    public func unloadAllModels() {
        asrEngine.unload()
        gemmaAnalyzer.unload()
        reframer.unload()
    }

    public func runFullPipeline(
        videoURL: URL,
        outputDirectory: URL,
        config: PipelineConfig = PipelineConfig(),
        onProgress: (@Sendable (PipelineProgress) -> Void)? = nil
    ) async throws -> PipelineResult {
        let totalStart = CFAbsoluteTimeGetCurrent()
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        onProgress?(PipelineProgress(stage: .extractingAudio, fraction: 0.02, message: "Inspecting \(videoURL.lastPathComponent)..."))
        let metadata = try await VideoInspector.inspect(url: videoURL)
        let playableURL = try await VideoInspector.ensurePlayableURL(for: videoURL)

        // Stage 1: On-device ASR (Qwen3-ASR 0.6B via LiteRT on Metal GPU)
        let transcript = try await asrEngine.transcribeVideo(at: playableURL) { frac, msg in
            onProgress?(PipelineProgress(
                stage: .transcribing,
                fraction: 0.05 + frac * 0.35,
                message: msg,
                activeBackend: .gpu
            ))
        }
        // Release ASR weights before loading Gemma 4 + RF-DETR to keep unified memory low
        asrEngine.unload()

        // Stage 2: On-device Viral Clip Selection (Gemma 4 31B via LiteRT-LM on Metal GPU)
        let llmBackendHint = config.llmModel.preferredBackend
        let (discoveredClips, gemmaBackend, _) = try await gemmaAnalyzer.findViralClips(
            in: transcript,
            config: config
        ) { frac, msg in
            onProgress?(PipelineProgress(
                stage: .analyzingClips,
                fraction: 0.40 + frac * 0.22,
                message: msg,
                activeBackend: llmBackendHint
            ))
        }
        gemmaAnalyzer.unload()

        var clips = discoveredClips
        var visionBackend: HardwareBackend? = nil

        // Stage 2b: Waveform-verified acoustic boundary refinement so audio never cuts mid-word
        // or bleeds into the first word of the following sentence.
        for i in clips.indices {
            try Task.checkCancellation()
            let curEnd = clips[i].endTime
            // Check how much acoustic headroom exists before the next spoken segment starts
            let nextSeg = transcript.segments.first(where: { $0.startTime >= curEnd - 0.05 })
            let gapToNext = nextSeg.map { max(0, $0.startTime - curEnd) } ?? 1.5
            // At a true VAD pause boundary (gap >= 0.05s), only allow tight fine-tuning so we never
            // wander into the next sentence; at an internal split, allow up to 0.75s to finish the final word.
            let maxExt: TimeInterval = gapToNext >= 0.05 ? min(0.45, max(0.15, gapToNext + 0.12)) : 0.75

            let probeStart = max(0, clips[i].startTime - 1.5)
            let probeEnd = min(metadata.duration, curEnd + maxExt + 1.0)
            if let probeSamples = try? await VideoInspector.extractAudioPCM16kMono(
                from: playableURL,
                start: probeStart,
                end: probeEnd
            ) {
                let (refinedStart, refinedEnd) = AudioVADChunker.refineClipBounds(
                    samples: probeSamples,
                    sampleRate: 16_000,
                    windowOrigin: probeStart,
                    clipStart: clips[i].startTime,
                    clipEnd: curEnd,
                    videoDuration: metadata.duration,
                    maxEndExtension: maxExt
                )
                clips[i].startTime = refinedStart
                clips[i].endTime = refinedEnd
                clips[i].segments = Gemma4ClipAnalyzer.extractSegmentsForClip(
                    allSegments: transcript.segments,
                    startTime: refinedStart,
                    endTime: refinedEnd
                )
            }
        }

        // Stage 3: On-device AI Active-Speaker 9:16 Auto-Reframing (RF-DETR Nano on ANE)
        let totalClipCount = max(1, clips.count)
        if config.enableAutoReframe && config.aspectRatio != .original {
            for i in clips.indices {
                try Task.checkCancellation()
                let clipBase = 0.62 + 0.16 * (Double(i) / Double(totalClipCount))
                let clipSpan = 0.16 / Double(totalClipCount)
                let track = try await reframer.trackClip(
                    videoURL: playableURL,
                    start: clips[i].startTime,
                    end: clips[i].endTime,
                    sampleFPS: config.reframeSampleFPS
                ) { frac, msg in
                    onProgress?(PipelineProgress(
                        stage: .reframing,
                        fraction: clipBase + frac * clipSpan,
                        message: "Clip \(i + 1)/\(totalClipCount): \(msg)",
                        activeBackend: ModelRegistry.supportsAppleCoreAIANE ? .ane : .gpu
                    ))
                }
                clips[i].cropTrack = track
                visionBackend = track.backend
            }
            reframer.unload()
        }

        // Stage 4: Export finished shorts with dynamic subtitles
        if config.exportAllImmediately {
            for i in clips.indices {
                try Task.checkCancellation()
                let slug = String(format: "short_%02d_score%d_%@", clips[i].rank, clips[i].score, clips[i].safeFileSlug)
                let mp4URL = outputDirectory.appendingPathComponent("\(slug).mp4")
                let srtURL = outputDirectory.appendingPathComponent("\(slug).srt")

                let clipBase = 0.78 + 0.21 * (Double(i) / Double(totalClipCount))
                let clipSpan = 0.21 / Double(totalClipCount)

                try await ShortVideoExporter.exportShort(
                    sourceVideoURL: playableURL,
                    clip: clips[i],
                    outputVideoURL: mp4URL,
                    outputSRTURL: srtURL,
                    style: config.subtitleStyle,
                    aspectRatio: config.aspectRatio
                ) { frac, msg in
                    onProgress?(PipelineProgress(
                        stage: .rendering,
                        fraction: clipBase + frac * clipSpan,
                        message: "Clip \(i + 1)/\(totalClipCount): \(msg)",
                        activeBackend: .gpu
                    ))
                }
                clips[i].exportedVideoPath = mp4URL.path
                clips[i].exportedSRTPath = srtURL.path
            }
        }

        let totalElapsed = CFAbsoluteTimeGetCurrent() - totalStart
        onProgress?(PipelineProgress(
            stage: .completed,
            fraction: 1.0,
            message: String(format: "Generated %d short(s) in %.1fs", clips.count, totalElapsed),
            activeBackend: gemmaBackend
        ))

        return PipelineResult(
            metadata: metadata,
            transcript: transcript,
            clips: clips,
            gemmaBackend: gemmaBackend,
            visionBackend: visionBackend,
            totalElapsedSeconds: totalElapsed
        )
    }

    /// Re-exports a single clip (e.g. after changing subtitle style, aspect ratio, or trim range in UI).
    public func exportSingleClip(
        videoURL: URL,
        clip: ViralClipCandidate,
        outputDirectory: URL,
        style: SubtitleStyle,
        aspectRatio: AspectRatioPreset,
        reframeIfMissing: Bool = true,
        onProgress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> ViralClipCandidate {
        var updated = clip
        let playableURL = try await VideoInspector.ensurePlayableURL(for: videoURL)
        if reframeIfMissing && aspectRatio != .original && updated.cropTrack == nil {
            updated.cropTrack = try await reframer.trackClip(
                videoURL: playableURL,
                start: updated.startTime,
                end: updated.endTime
            ) { frac, msg in
                onProgress?(frac * 0.35, msg)
            }
        }

        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let slug = String(format: "short_%02d_%@_%@", updated.rank, style.rawValue, updated.safeFileSlug)
        let mp4URL = outputDirectory.appendingPathComponent("\(slug).mp4")
        let srtURL = outputDirectory.appendingPathComponent("\(slug).srt")

        try await ShortVideoExporter.exportShort(
            sourceVideoURL: playableURL,
            clip: updated,
            outputVideoURL: mp4URL,
            outputSRTURL: srtURL,
            style: style,
            aspectRatio: aspectRatio
        ) { frac, msg in
            onProgress?(0.35 + frac * 0.65, msg)
        }

        updated.exportedVideoPath = mp4URL.path
        updated.exportedSRTPath = srtURL.path
        return updated
    }
}
