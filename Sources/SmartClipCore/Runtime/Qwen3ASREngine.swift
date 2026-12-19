import CLiteRTLM
import Foundation

public enum Qwen3ASRError: LocalizedError {
    case runtimeError(String)

    public var errorDescription: String? {
        switch self {
        case .runtimeError(let msg): return "Qwen3-ASR LiteRT-LM error: \(msg)"
        }
    }
}

/// On-device multilingual speech-to-text using `litert-community/Qwen3-ASR-1.7B`
/// running on Apple Silicon Metal GPU via LiteRT-LM (ANE N/A on `litert-community`).
public final class Qwen3ASREngine: @unchecked Sendable {
    private let lock = NSLock()
    private var engineHandle: OpaquePointer?
    private var loadedModelPath: String?

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        lock.lock()
        let handle = engineHandle
        engineHandle = nil
        loadedModelPath = nil
        lock.unlock()
        if let handle {
            litert_lm_engine_delete(handle)
        }
    }

    public func ensureLoaded(
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> SmartClipModelSpec {
        let spec = ModelRegistry.shared.preferredASRSpec()
        let modelURL = try await ModelRegistry.shared.ensureModel(spec, progress: progress)

        lock.lock()
        let alreadyLoaded = (engineHandle != nil && loadedModelPath == modelURL.path)
        lock.unlock()
        if alreadyLoaded {
            return spec
        }

        progress?(0.95, "Loading Qwen3-ASR 1.7B on Metal GPU...")
        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path

        let newHandle: OpaquePointer = try await Task.detached(priority: .userInitiated) {
            var settings: OpaquePointer?
            // Qwen3-ASR 1.7B: 28-layer LM on Metal GPU + in-graph Whisper log-mel audio encoder on CPU
            try Self.check(
                litert_lm_engine_settings_create(modelURL.path, "gpu", nil, "cpu", &settings),
                "litert_lm_engine_settings_create(gpu/cpu)"
            )
            guard let settings else {
                throw Qwen3ASRError.runtimeError("Failed to allocate LiteRT-LM settings for Qwen3-ASR.")
            }
            defer { litert_lm_engine_settings_delete(settings) }

            try Self.check(
                litert_lm_engine_settings_set_cache_dir(settings, cacheDir),
                "litert_lm_engine_settings_set_cache_dir"
            )
            try Self.check(
                litert_lm_engine_settings_set_max_num_tokens(settings, 1024),
                "litert_lm_engine_settings_set_max_num_tokens"
            )

            var engine: OpaquePointer?
            try Self.check(
                litert_lm_engine_create(settings, &engine),
                "litert_lm_engine_create(qwen3-asr)"
            )
            guard let engine else {
                throw Qwen3ASRError.runtimeError("LiteRT-LM Qwen3-ASR engine returned NULL.")
            }
            return engine
        }.value

        lock.lock()
        let old = engineHandle
        engineHandle = newHandle
        loadedModelPath = modelURL.path
        lock.unlock()
        if let old {
            litert_lm_engine_delete(old)
        }
        return spec
    }

    /// Transcribes a full video file into timed segments + energy-aligned word timings.
    public func transcribeVideo(
        at videoURL: URL,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> TranscriptResult {
        let startClock = CFAbsoluteTimeGetCurrent()
        let spec = try await ensureLoaded(progress: { frac, msg in
            progress?(frac * 0.15, msg)
        })

        progress?(0.18, "Extracting 16 kHz mono audio...")
        let samples = try await VideoInspector.extractAudioPCM16kMono(from: videoURL)
        let totalDuration = Double(samples.count) / 16_000.0

        progress?(0.22, "Detecting speech intervals via energy VAD...")
        let windows = AudioVADChunker.chunkSpeechWindows(samples: samples, sampleRate: 16_000)

        var allSegments: [TranscriptSegment] = []
        var languageCounts: [String: Int] = [:]
        var nextSegmentID = 1

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("smartclip_asr_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let totalWindows = max(1, windows.count)
        for (idx, window) in windows.enumerated() {
            try Task.checkCancellation()
            let frac = 0.22 + 0.76 * (Double(idx) / Double(totalWindows))
            progress?(
                frac,
                "Transcribing speech window \(idx + 1)/\(totalWindows) (\(SRTFormatter.formatShortTimestamp(window.start)) - \(SRTFormatter.formatShortTimestamp(window.end)))..."
            )

            let startSample = max(0, min(samples.count, Int((window.start * 16_000.0).rounded())))
            let endSample = max(startSample, min(samples.count, Int((window.end * 16_000.0).rounded())))
            guard endSample - startSample >= 3200 else { continue } // >= 0.2s

            let wavURL = tempDir.appendingPathComponent("chunk_\(idx).wav")
            try VideoInspector.writeWAV16kMono(samples: samples[startSample..<endSample], to: wavURL)
            defer { try? FileManager.default.removeItem(at: wavURL) }

            let output = try await transcribeWAV(at: wavURL.path)
            let cleaned = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { continue }

            if let lang = output.language, !lang.isEmpty {
                languageCounts[lang, default: 0] += 1
            }

            // Refine each VAD window into crisp sentence-level subtitle cues with energy-aligned word timing
            let subCues = Self.splitIntoTimedSegments(
                text: cleaned,
                language: output.language,
                windowStart: window.start,
                windowEnd: window.end,
                windowSamples: samples[startSample..<endSample],
                startingID: nextSegmentID
            )
            nextSegmentID += subCues.count
            allSegments.append(contentsOf: subCues)
        }

        let dominantLanguage = languageCounts.max(by: { $0.value < $1.value })?.key
        let elapsed = CFAbsoluteTimeGetCurrent() - startClock
        progress?(1.0, String(format: "Transcribed %d segments in %.1fs (%.1fx RT)", allSegments.count, elapsed, totalDuration / max(0.1, elapsed)))

        return TranscriptResult(
            videoPath: videoURL.path,
            duration: totalDuration,
            language: dominantLanguage,
            segments: allSegments,
            modelID: spec.id,
            backend: .gpu,
            elapsedSeconds: elapsed
        )
    }

    // MARK: - Single-Window LiteRT-LM Inference

    internal struct ChunkOutput: Sendable {
        let language: String?
        let text: String
    }

    private func transcribeWAV(at wavPath: String, maxOutputTokens: Int = 512) async throws -> ChunkOutput {
        try await Task.detached(priority: .userInitiated) { [self] in
            try self.transcribeWAVSync(at: wavPath, maxOutputTokens: maxOutputTokens)
        }.value
    }

    private func transcribeWAVSync(at wavPath: String, maxOutputTokens: Int) throws -> ChunkOutput {
        lock.lock()
        defer { lock.unlock() }

        guard let engine = engineHandle else {
            throw Qwen3ASRError.runtimeError("Qwen3-ASR engine is not loaded.")
        }

        var sessionConfig: OpaquePointer?
        try Self.check(litert_lm_session_config_create(&sessionConfig), "litert_lm_session_config_create")
        guard let sessionConfig else { throw Qwen3ASRError.runtimeError("Null session config.") }
        defer { litert_lm_session_config_delete(sessionConfig) }

        var samplerParams: OpaquePointer?
        if litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopK, &samplerParams) == kLiteRtLmStatusOk,
           let samplerParams {
            defer { litert_lm_sampler_params_delete(samplerParams) }
            _ = litert_lm_sampler_params_set_top_k(samplerParams, 1)
            _ = litert_lm_sampler_params_set_temperature(samplerParams, 0.0)
            _ = litert_lm_sampler_params_set_seed(samplerParams, 42)
            _ = litert_lm_session_config_set_sampler_params(sessionConfig, samplerParams)
        }

        var convConfig: OpaquePointer?
        try Self.check(litert_lm_conversation_config_create(&convConfig), "litert_lm_conversation_config_create")
        guard let convConfig else { throw Qwen3ASRError.runtimeError("Null conversation config.") }
        defer { litert_lm_conversation_config_delete(convConfig) }

        try Self.check(
            litert_lm_conversation_config_set_session_config(convConfig, sessionConfig),
            "litert_lm_conversation_config_set_session_config"
        )

        var conversation: OpaquePointer?
        try Self.check(
            litert_lm_conversation_create(engine, convConfig, &conversation),
            "litert_lm_conversation_create"
        )
        guard let conversation else { throw Qwen3ASRError.runtimeError("Null conversation.") }
        defer { litert_lm_conversation_delete(conversation) }

        var optionalArgs: OpaquePointer?
        try Self.check(
            litert_lm_conversation_optional_args_create(&optionalArgs),
            "litert_lm_conversation_optional_args_create"
        )
        guard let optionalArgs else { throw Qwen3ASRError.runtimeError("Null optional args.") }
        defer { litert_lm_conversation_optional_args_delete(optionalArgs) }
        _ = litert_lm_conversation_optional_args_set_max_output_tokens(optionalArgs, Int32(maxOutputTokens))

        let payload: [String: Any] = [
            "role": "user",
            "content": [
                ["type": "audio", "path": wavPath]
            ]
        ]
        let payloadData = try JSONSerialization.data(withJSONObject: payload)
        guard let payloadJSON = String(data: payloadData, encoding: .utf8) else {
            throw Qwen3ASRError.runtimeError("Failed to encode audio payload JSON.")
        }

        var responsePtr: OpaquePointer?
        try Self.check(
            litert_lm_conversation_send_message(conversation, payloadJSON, nil, optionalArgs, &responsePtr),
            "litert_lm_conversation_send_message(audio)"
        )
        guard let responsePtr else { throw Qwen3ASRError.runtimeError("Null response.") }
        defer { litert_lm_json_response_delete(responsePtr) }

        var responseCStr: UnsafePointer<CChar>?
        try Self.check(
            litert_lm_json_response_get_string(responsePtr, &responseCStr),
            "litert_lm_json_response_get_string"
        )
        guard let responseCStr else { throw Qwen3ASRError.runtimeError("Null response string.") }

        let rawText = Self.extractAssistantText(fromResponseJSON: String(cString: responseCStr))
        return Self.parseQwen3ASROutput(rawText)
    }

    internal static func parseQwen3ASROutput(_ raw: String) -> ChunkOutput {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return ChunkOutput(language: nil, text: "") }

        var language: String?
        var transcript = trimmed

        if let markerRange = trimmed.range(of: "<asr_text>") {
            let prefix = String(trimmed[..<markerRange.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            if prefix.lowercased().hasPrefix("language ") {
                let lang = String(prefix.dropFirst("language ".count)).trimmingCharacters(in: .whitespacesAndNewlines)
                if !lang.isEmpty && lang.lowercased() != "none" {
                    language = lang
                }
            }
            transcript = String(trimmed[markerRange.upperBound...])
        } else if trimmed.lowercased().hasPrefix("language ") {
            return ChunkOutput(language: nil, text: "")
        }

        transcript = SRTFormatter.cleanASRText(transcript)
        return ChunkOutput(language: language, text: transcript)
    }

    private static func extractAssistantText(fromResponseJSON rawJSON: String) -> String {
        guard let data = rawJSON.data(using: .utf8),
              let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return rawJSON
        }
        if let str = dict["content"] as? String { return str }
        if let items = dict["content"] as? [[String: Any]] {
            let texts = items.compactMap { ($0["type"] as? String) == "text" ? ($0["text"] as? String) : nil }
            if !texts.isEmpty { return texts.joined() }
        }
        return rawJSON
    }

    // MARK: - Sentence Splitting & Energy-Guided Word Timing Alignment

    /// Splits a transcribed window into natural sentence-level segments and aligns
    /// timing to the speech energy envelope inside the window for crisp dynamic subtitles.
    public static func splitIntoTimedSegments(
        text: String,
        language: String?,
        windowStart: TimeInterval,
        windowEnd: TimeInterval,
        windowSamples: ArraySlice<Float>,
        startingID: Int
    ) -> [TranscriptSegment] {
        // Trim leading/trailing silence inside the VAD window using energy bounds
        let (speechStartOffset, speechEndOffset) = AudioVADChunker.tightSpeechBounds(
            samples: windowSamples,
            sampleRate: 16_000
        )
        let activeStart = windowStart + speechStartOffset
        let activeEnd = max(activeStart + 0.25, min(windowEnd, windowStart + speechEndOffset))

        let sentences = splitSentences(text)
        guard !sentences.isEmpty else { return [] }

        // Weight each sentence by spoken length so timing follows actual speech duration
        let weights = sentences.map { Double(max(4, $0.count)) }
        let totalWeight = max(1.0, weights.reduce(0, +))
        let totalActiveDur = activeEnd - activeStart

        // Build cumulative speech-energy CDF across [speechStartOffset, speechEndOffset]
        // so phrase boundaries snap closer to actual voice pauses!
        let energyCDF = AudioVADChunker.speechEnergyCDF(
            samples: windowSamples,
            sampleRate: 16_000,
            startOffset: speechStartOffset,
            endOffset: speechEndOffset
        )

        var segments: [TranscriptSegment] = []
        var cumWeight = 0.0
        for (i, sentence) in sentences.enumerated() {
            let fracStart = cumWeight / totalWeight
            cumWeight += weights[i]
            let fracEnd = (i == sentences.count - 1) ? 1.0 : (cumWeight / totalWeight)

            let segStart = activeStart + mapFraction(fracStart, throughCDF: energyCDF, duration: totalActiveDur)
            let segEnd = max(segStart + 0.25, activeStart + mapFraction(fracEnd, throughCDF: energyCDF, duration: totalActiveDur))

            let words = SRTFormatter.synthesizeWordTimings(text: sentence, startTime: segStart, endTime: segEnd)
            segments.append(
                TranscriptSegment(
                    id: startingID + i,
                    startTime: segStart,
                    endTime: segEnd,
                    text: sentence,
                    language: language,
                    words: words
                )
            )
        }
        return segments
    }

    private static func mapFraction(_ frac: Double, throughCDF cdf: [Double], duration: TimeInterval) -> TimeInterval {
        let clamped = max(0.0, min(1.0, frac))
        guard cdf.count >= 2 else { return clamped * duration }
        // Blend 65% energy-CDF + 35% linear to prevent over-warping on loud spikes
        var idx = 0
        while idx < cdf.count - 1 && cdf[idx] < clamped {
            idx += 1
        }
        let energyFrac = Double(idx) / Double(cdf.count - 1)
        let blended = energyFrac * 0.65 + clamped * 0.35
        return blended * duration
    }

    private static func splitSentences(_ text: String) -> [String] {
        var result: [String] = []
        var current = ""
        let terminators: Set<Character> = [".", "!", "?", "。", "！", "？"]

        for ch in text {
            current.append(ch)
            if terminators.contains(ch) {
                let trimmed = current.trimmingCharacters(in: .whitespacesAndNewlines)
                if !trimmed.isEmpty {
                    result.append(trimmed)
                }
                current = ""
            }
        }
        let rem = current.trimmingCharacters(in: .whitespacesAndNewlines)
        if !rem.isEmpty {
            result.append(rem)
        }

        // Merge tiny fragments (< 12 chars) with their neighbor unless single sentence
        if result.count <= 1 { return result }
        var merged: [String] = []
        for piece in result {
            if let last = merged.last, (piece.count < 12 || last.count < 12), (last.count + piece.count) <= 110 {
                merged[merged.count - 1] = last + " " + piece
            } else {
                merged.append(piece)
            }
        }
        return merged
    }

    private static func check(_ status: LiteRtLmStatusCode, _ op: String) throws {
        guard status == kLiteRtLmStatusOk else {
            let detail = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "status \(status.rawValue)"
            throw Qwen3ASRError.runtimeError("\(op) failed: \(detail)")
        }
    }
}

// MARK: - 16 kHz Mono PCM Energy VAD Chunker

public enum AudioVADChunker {
    public struct SpeechWindow: Equatable, Sendable {
        public let start: TimeInterval
        public let end: TimeInterval

        public init(start: TimeInterval, end: TimeInterval) {
            self.start = start
            self.end = end
        }
    }

    /// Segments audio into speech-aligned windows (target 8-18s, hard cap 26s for Qwen3-ASR 30s limit).
    public static func chunkSpeechWindows(
        samples: [Float],
        sampleRate: Int = 16_000,
        targetDuration: TimeInterval = 14.0,
        maxDuration: TimeInterval = 26.0
    ) -> [SpeechWindow] {
        let totalDuration = Double(samples.count) / Double(sampleRate)
        guard totalDuration > 0.2 else { return [] }
        if totalDuration <= maxDuration {
            return [SpeechWindow(start: 0, end: totalDuration)]
        }

        // Compute 50ms RMS energy frames
        let frameSize = sampleRate / 20 // 800 samples = 50ms
        let frameCount = max(1, samples.count / frameSize)
        var rms = [Float](repeating: 0, count: frameCount)
        for f in 0..<frameCount {
            let base = f * frameSize
            let end = min(samples.count, base + frameSize)
            var sum: Float = 0
            for i in base..<end {
                let s = samples[i]
                sum += s * s
            }
            rms[f] = sqrt(sum / Float(max(1, end - base)))
        }

        let sortedRMS = rms.sorted()
        let noiseFloor = sortedRMS[min(sortedRMS.count - 1, Int(Double(sortedRMS.count) * 0.15))]
        let peakRef = sortedRMS[min(sortedRMS.count - 1, Int(Double(sortedRMS.count) * 0.90))]
        let silenceThresh = max(0.004, noiseFloor + (peakRef - noiseFloor) * 0.12)

        var windows: [SpeechWindow] = []
        var cursorFrame = 0
        let minFrames = Int(6.0 * 20.0)
        let targetFrames = Int(targetDuration * 20.0)
        let maxFrames = Int(maxDuration * 20.0)

        while cursorFrame < frameCount {
            // Skip leading prolonged silence (> 1.5s)
            var speechStart = cursorFrame
            while speechStart < frameCount && rms[speechStart] < silenceThresh {
                speechStart += 1
            }
            if speechStart >= frameCount { break }
            // Keep 150ms lead-in padding
            speechStart = max(cursorFrame, speechStart - 3)

            let remaining = frameCount - speechStart
            if remaining <= maxFrames {
                windows.append(SpeechWindow(
                    start: Double(speechStart) * 0.05,
                    end: totalDuration
                ))
                break
            }

            // Search for lowest-energy pause between [minFrames, maxFrames], preferring close to targetFrames
            let searchStart = speechStart + minFrames
            let searchEnd = min(frameCount - 1, speechStart + maxFrames)
            var bestCut = speechStart + targetFrames
            var bestScore = Float.greatestFiniteMagnitude

            for f in searchStart...searchEnd {
                // Local 250ms average RMS around candidate cut
                let lo = max(0, f - 2)
                let hi = min(frameCount - 1, f + 2)
                var avgEnergy: Float = 0
                for k in lo...hi { avgEnergy += rms[k] }
                avgEnergy /= Float(hi - lo + 1)

                let distFromTarget = abs(Float(f - (speechStart + targetFrames))) / Float(maxFrames)
                let score = avgEnergy * 10.0 + distFromTarget * 0.08
                if score < bestScore {
                    bestScore = score
                    bestCut = f
                }
            }

            let startSec = Double(speechStart) * 0.05
            let endSec = min(totalDuration, Double(bestCut) * 0.05)
            if endSec - startSec >= 0.3 {
                windows.append(SpeechWindow(start: startSec, end: endSec))
            }
            cursorFrame = bestCut
        }

        return windows.isEmpty ? [SpeechWindow(start: 0, end: min(totalDuration, maxDuration))] : windows
    }

    /// Finds tight speech start/end offsets inside a single VAD window to avoid dead air at cue edges.
    public static func tightSpeechBounds(
        samples: ArraySlice<Float>,
        sampleRate: Int = 16_000
    ) -> (startOffset: TimeInterval, endOffset: TimeInterval) {
        let totalDur = Double(samples.count) / Double(sampleRate)
        let frameSize = sampleRate / 50 // 20ms
        let frameCount = samples.count / frameSize
        guard frameCount >= 4 else { return (0, totalDur) }

        var rms = [Float](repeating: 0, count: frameCount)
        let baseIdx = samples.startIndex
        for f in 0..<frameCount {
            let s0 = baseIdx + f * frameSize
            var sum: Float = 0
            for i in 0..<frameSize {
                let v = samples[s0 + i]
                sum += v * v
            }
            rms[f] = sqrt(sum / Float(frameSize))
        }

        let peak = rms.max() ?? 0
        let thresh = max(0.004, peak * 0.08)

        var firstSpeech = 0
        while firstSpeech < frameCount && rms[firstSpeech] < thresh {
            firstSpeech += 1
        }
        var lastSpeech = frameCount - 1
        while lastSpeech > firstSpeech && rms[lastSpeech] < thresh {
            lastSpeech -= 1
        }

        if firstSpeech >= lastSpeech {
            return (0, totalDur)
        }
        let startSec = max(0, Double(max(0, firstSpeech - 3)) * 0.02)
        let endSec = min(totalDur, Double(min(frameCount, lastSpeech + 5)) * 0.02)
        return (startSec, max(startSec + 0.2, endSec))
    }

    /// Builds a normalized cumulative energy distribution across [startOffset, endOffset].
    public static func speechEnergyCDF(
        samples: ArraySlice<Float>,
        sampleRate: Int = 16_000,
        startOffset: TimeInterval,
        endOffset: TimeInterval
    ) -> [Double] {
        let startIdx = samples.startIndex + max(0, Int((startOffset * Double(sampleRate)).rounded()))
        let endIdx = min(samples.endIndex, samples.startIndex + Int((endOffset * Double(sampleRate)).rounded()))
        let count = endIdx - startIdx
        guard count > 800 else { return [0, 1] }

        let bins = 64
        let binSize = max(1, count / bins)
        var energies = [Double](repeating: 0, count: bins)
        for b in 0..<bins {
            let s0 = startIdx + b * binSize
            let s1 = min(endIdx, s0 + binSize)
            var sum = 0.0
            for i in s0..<s1 {
                let v = Double(samples[i])
                sum += v * v
            }
            // Add tiny floor so silence still advances smoothly
            energies[b] = sqrt(sum / Double(max(1, s1 - s0))) + 0.008
        }

        let total = max(1e-6, energies.reduce(0, +))
        var cdf = [Double](repeating: 0, count: bins + 1)
        var running = 0.0
        for b in 0..<bins {
            running += energies[b]
            cdf[b + 1] = min(1.0, running / total)
        }
        cdf[bins] = 1.0
        return cdf
    }
}
