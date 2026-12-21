import Foundation
import LiteClipCore

@main
struct LiteClipCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let command = args.first else {
            printUsage()
            exit(0)
        }
        let rest = Array(args.dropFirst())

        do {
            switch command {
            case "run":
                try await handleRun(rest)
            case "models":
                try await handleModels(rest)
            case "transcribe":
                try await handleTranscribe(rest)
            case "analyze":
                try await handleAnalyze(rest)
            case "track":
                try await handleTrack(rest)
            case "render":
                try await handleRender(rest)
            case "-h", "--help", "help":
                printUsage()
            default:
                fputs("Unknown command: \(command)\n\n", stderr)
                printUsage()
                exit(1)
            }
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    // MARK: - Subcommands

    private static func handleModels(_ args: [String]) async throws {
        let downloadAll = args.contains("--download-all")
        let downloadOneID = flagValue(args, "--download")
        let removeOneID = flagValue(args, "--remove") ?? flagValue(args, "--delete")
        let removeAll = args.contains("--remove-all") || args.contains("--delete-all")

        let aneOK = ModelRegistry.supportsAppleCoreAIANE
        print("LiteClip On-Device Model Registry")
        print("macOS Apple Core AI ANE: \(aneOK ? "AVAILABLE" : "UNAVAILABLE (macOS 27+ required for ANE)")")
        print("Cache root: \(ModelRegistry.shared.rootURL.path)")

        if let removeID = removeOneID {
            guard let spec = LiteClipModelSpec.spec(withID: removeID) else {
                throw CLIError("Unknown model ID '\(removeID)'. Run `liteclip-cli models` to list valid IDs.")
            }
            let freed = try ModelRegistry.shared.removeModel(spec)
            let formatted = ByteCountFormatter.string(fromByteCount: freed, countStyle: .file)
            print("\nRemoved \(spec.displayName) (freed \(formatted)).")
        }

        if removeAll {
            let freed = try ModelRegistry.shared.removeAllOwnedModels()
            let formatted = ByteCountFormatter.string(fromByteCount: freed, countStyle: .file)
            print("\nRemoved all LiteClip-owned downloaded models & caches (freed \(formatted)).")
        }

        if let dlID = downloadOneID {
            guard let spec = LiteClipModelSpec.spec(withID: dlID) else {
                throw CLIError("Unknown model ID '\(dlID)'. Run `liteclip-cli models` to list valid IDs.")
            }
            if spec.preferredBackend == .ane && !spec.isDirectoryBundle && aneOK {
                _ = try await LiteRTDispatchManager.shared.ensureAppleCoreAIDispatchDirectory { msg in
                    print("  [dispatch] \(msg)")
                }
            }
            let url = try await ModelRegistry.shared.ensureModel(spec) { frac, msg in
                if Int(frac * 100) % 10 == 0 || frac >= 1.0 {
                    print(String(format: "  [%@] %3.0f%% %@", spec.preferredBackend.badgeLabel, frac * 100, msg))
                }
            }
            print("  Ready: \(spec.displayName) -> \(url.path)")
        }

        if downloadAll {
            if aneOK {
                let dir = try await LiteRTDispatchManager.shared.ensureAppleCoreAIDispatchDirectory { msg in
                    print("  [dispatch] \(msg)")
                }
                print("  [dispatch] Ready: \(dir.path)/libLiteRtDispatch_AppleCoreAI.dylib")
            }
            for spec in LiteClipModelSpec.defaultStack {
                let url = try await ModelRegistry.shared.ensureModel(spec) { frac, msg in
                    if Int(frac * 100) % 10 == 0 || frac >= 1.0 {
                        print(String(format: "  [%@] %3.0f%% %@", spec.preferredBackend.badgeLabel, frac * 100, msg))
                    }
                }
                print("  Ready: \(spec.displayName) -> \(url.path)")
            }
        }

        let ownedBytes = ModelRegistry.shared.totalOwnedStorageBytes()
        print("LiteClip owned disk usage: \(ByteCountFormatter.string(fromByteCount: ownedBytes, countStyle: .file))\n")

        print("Supported Models:")
        for spec in LiteClipModelSpec.allSpecs {
            let loc = ModelRegistry.shared.cacheLocation(for: spec)
            let status: String
            switch loc {
            case .notDownloaded:
                status = "NOT DOWNLOADED"
            case .liteClipOwned(_, let mBytes, let cBytes):
                let totalStr = ByteCountFormatter.string(fromByteCount: mBytes + cBytes, countStyle: .file)
                status = "CACHED (LiteClip · \(totalStr))"
            case .sharedExternal(_, _, let cBytes, let app):
                let cacheNote = cBytes > 0 ? " + \(ByteCountFormatter.string(fromByteCount: cBytes, countStyle: .file)) cache" : ""
                status = "SHARED (\(app)\(cacheNote))"
            }
            print("  - [\(spec.preferredBackend.badgeLabel)] \(spec.id)  |  \(spec.displayName) (\(spec.formattedSize)) [\(status)]")
            print("    Repo: https://huggingface.co/\(spec.repoID) (\(spec.fileName))")
            if let path = loc.fileURL?.path {
                print("    Path: \(path)")
            }
        }
    }

    private static func handleTranscribe(_ args: [String]) async throws {
        guard let videoPath = positionalArg(args, index: 0) else {
            throw CLIError("Usage: liteclip-cli transcribe <video> [--out transcript.json] [--srt out.srt]")
        }
        let videoURL = URL(fileURLWithPath: videoPath)
        let outJSON = flagValue(args, "--out")
        let outSRT = flagValue(args, "--srt")

        let engine = Qwen3ASREngine()
        let result = try await engine.transcribeVideo(at: videoURL) { frac, msg in
            fputs(String(format: "\r[ASR %3.0f%%] %@", frac * 100, msg), stderr)
        }
        fputs("\n", stderr)

        print(String(format: "Language: %@ | Segments: %d | Duration: %.1fs | Elapsed: %.1fs (%.1fx RT) | Backend: %@",
                     result.language ?? "auto", result.segments.count, result.duration,
                     result.elapsedSeconds, result.realTimeFactor, result.backend.badgeLabel))

        for seg in result.segments.prefix(10) {
            print(String(format: "  [%5.1f - %5.1f] %@", seg.startTime, seg.endTime, seg.text))
        }
        if result.segments.count > 10 {
            print("  ... (\(result.segments.count - 10) more segments)")
        }

        if let outJSON {
            try writeJSON(result, to: URL(fileURLWithPath: outJSON))
            print("Saved transcript JSON: \(outJSON)")
        }
        if let outSRT {
            let srt = SRTFormatter.exportSRT(segments: result.segments)
            try srt.write(to: URL(fileURLWithPath: outSRT), atomically: true, encoding: .utf8)
            print("Saved SRT: \(outSRT)")
        }
    }

    private static func handleAnalyze(_ args: [String]) async throws {
        guard let transcriptPath = positionalArg(args, index: 0) else {
            throw CLIError("Usage: liteclip-cli analyze <transcript.json> [--clips 3] [--length 15s|30s|60s|auto] [--min-sec 10] [--max-sec 20] [--focus <text>] [--out clips.json]")
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: transcriptPath))
        let transcript = try JSONDecoder().decode(TranscriptResult.self, from: data)

        var config = PipelineConfig()
        if let n = flagValue(args, "--clips").flatMap(Int.init) { config.maxClips = n }
        if let l = flagValue(args, "--length") {
            guard let preset = ClipLengthPreset.parseCLI(l) else {
                throw CLIError("Unknown length preset '\(l)'. Supported: 15s, 30s, 60s, auto")
            }
            config.lengthPreset = preset
        }
        if let v = flagValue(args, "--min-sec").flatMap(Double.init) { config.minClipSeconds = v }
        if let v = flagValue(args, "--max-sec").flatMap(Double.init) { config.maxClipSeconds = v }
        if let rawLLM = flagValue(args, "--llm") ?? flagValue(args, "--gemma") {
            guard let parsed = ClipLLMOption.parseCLI(rawLLM) else {
                throw CLIError("Unknown LLM '\(rawLLM)'. Supported: gemma4-26b-a4b-gpu, gemma4-31b-gpu")
            }
            config.llmModel = parsed
        }
        if let focus = flagValue(args, "--focus") { config.customFocusPrompt = focus }

        let analyzer = Gemma4ClipAnalyzer()
        let (clips, backend, elapsed) = try await analyzer.findViralClips(in: transcript, config: config) { frac, msg in
            fputs(String(format: "\r[LLM %3.0f%%] %@", frac * 100, msg), stderr)
        }
        fputs("\n", stderr)

        if args.contains("--verbose") {
            print("--- RAW LLM OUTPUT (\(analyzer.lastRawModelOutput.count) chars) ---")
            print(analyzer.lastRawModelOutput)
            print("--- END RAW LLM OUTPUT ---\n")
        }

        print(String(format: "%@ (%@) found %d viral clip(s) in %.1fs:\n", config.llmModel.displayName, backend.badgeLabel, clips.count, elapsed))
        for clip in clips {
            print("  #\(clip.rank) [Score \(clip.score)/100] \(clip.title)")
            print("     Range: \(clip.formattedRange) (\(clip.formattedDuration))")
            print("     Breakdown: Hook \(clip.breakdown.hook) | Flow \(clip.breakdown.flow) | Engagement \(clip.breakdown.engagement) | Share \(clip.breakdown.shareability)")
            print("     Hook: \(clip.hook)")
            print("     Why: \(clip.reason)")
            if !clip.highlightKeywords.isEmpty {
                print("     Keywords: \(clip.highlightKeywords.joined(separator: ", "))")
            }
            print("")
        }

        if let outPath = flagValue(args, "--out") {
            try writeJSON(clips, to: URL(fileURLWithPath: outPath))
            print("Saved clips JSON: \(outPath)")
        }
    }

    private static func handleTrack(_ args: [String]) async throws {
        guard let videoPath = positionalArg(args, index: 0) else {
            throw CLIError("Usage: liteclip-cli track <video> [--start 0] [--end 30] [--fps 2] [--out track.json]")
        }
        let videoURL = URL(fileURLWithPath: videoPath)
        let meta = try await VideoInspector.inspect(url: videoURL)
        let start = flagValue(args, "--start").flatMap(Double.init) ?? 0
        let end = flagValue(args, "--end").flatMap(Double.init) ?? min(meta.duration, start + 30)
        let fps = flagValue(args, "--fps").flatMap(Double.init) ?? 4.0

        let reframer = RFDETRReframer()
        let track = try await reframer.trackClip(videoURL: videoURL, start: start, end: end, sampleFPS: fps) { frac, msg in
            fputs(String(format: "\r[RF-DETR %3.0f%%] %@", frac * 100, msg), stderr)
        }
        fputs("\n", stderr)

        if args.contains("--verbose") {
            print("Signature: \(reframer.debugSignatureSummary)")
            if let firstFrame = try? await VideoInspector.sampleFrames(from: videoURL, start: start, end: min(end, start + 0.5), fps: 1).first,
               let (objs, ms) = try? reframer.detectObjects(in: firstFrame.image, scoreThreshold: 0.25) {
                print(String(format: "Frame 0 raw detections (%d objects, %.1f ms):", objs.count, ms))
                for obj in objs.prefix(6) {
                    let box = obj.box
                    print(String(format: "  cat=%d score=%.2f box=[x:%.2f..%.2f y:%.2f..%.2f] centerX=%.2f",
                                 obj.category, box.score, box.minX, box.maxX, box.minY, box.maxY, box.centerX))
                }
            }
        }

        let cuts = track.keyframes.filter(\.isCut).count
        print(String(format: "Model: %@ | Backend: %@ | Fully Accelerated: %@ | Avg Latency: %.1f ms/frame",
                     track.modelID, track.backend.badgeLabel, track.isFullyAccelerated ? "YES" : "NO", track.averageLatencyMs))
        print("Keyframes: \(track.keyframes.count) | Detected shot cuts: \(cuts)")
        for kf in track.keyframes.prefix(12) {
            print(String(format: "  t=%5.2fs  centerX=%.3f  conf=%.2f%@",
                         kf.time, kf.centerX, kf.confidence, kf.isCut ? "  [CUT]" : ""))
        }

        if let outPath = flagValue(args, "--out") {
            try writeJSON(track, to: URL(fileURLWithPath: outPath))
            print("Saved track JSON: \(outPath)")
        }
    }

    private static func handleRender(_ args: [String]) async throws {
        guard let videoPath = positionalArg(args, index: 0),
              let outPath = flagValue(args, "--out") else {
            throw CLIError("Usage: liteclip-cli render <video> --start <s> --end <e> --out short.mp4 [--transcript t.json] [--track tr.json] [--style pop|pill|neon|minimal] [--aspect 9:16|4:5|1:1|original]")
        }
        let videoURL = URL(fileURLWithPath: videoPath)
        let meta = try await VideoInspector.inspect(url: videoURL)
        let start = flagValue(args, "--start").flatMap(Double.init) ?? 0
        let end = flagValue(args, "--end").flatMap(Double.init) ?? min(meta.duration, start + 30)
        let style = flagValue(args, "--style").flatMap(SubtitleStyle.init(rawValue:)) ?? .viralPop
        let aspect = flagValue(args, "--aspect").flatMap(AspectRatioPreset.init(rawValue:)) ?? .vertical9x16
        let keywords = (flagValue(args, "--keywords") ?? "").split(separator: ",").map(String.init)

        var segments: [TranscriptSegment] = []
        if let tPath = flagValue(args, "--transcript") {
            let data = try Data(contentsOf: URL(fileURLWithPath: tPath))
            let transcript = try JSONDecoder().decode(TranscriptResult.self, from: data)
            segments = Gemma4ClipAnalyzer.extractSegmentsForClip(allSegments: transcript.segments, startTime: start, endTime: end)
        }

        var track: CropTrack?
        if let trPath = flagValue(args, "--track") {
            let data = try Data(contentsOf: URL(fileURLWithPath: trPath))
            track = try JSONDecoder().decode(CropTrack.self, from: data)
        }

        let clip = ViralClipCandidate(
            rank: 1,
            title: "Rendered Clip",
            hook: "",
            reason: "",
            score: 90,
            breakdown: ViralityBreakdown(hook: 90, flow: 90, engagement: 90, shareability: 90),
            startTime: start,
            endTime: end,
            highlightKeywords: keywords,
            segments: segments,
            cropTrack: track
        )

        let outURL = URL(fileURLWithPath: outPath)
        let srtURL = outURL.deletingPathExtension().appendingPathExtension("srt")
        try await ShortVideoExporter.exportShort(
            sourceVideoURL: videoURL,
            clip: clip,
            outputVideoURL: outURL,
            outputSRTURL: segments.isEmpty ? nil : srtURL,
            style: style,
            aspectRatio: aspect
        ) { frac, msg in
            fputs(String(format: "\r[Render %3.0f%%] %@", frac * 100, msg), stderr)
        }
        fputs("\n", stderr)
        print("Rendered short: \(outURL.path)")
    }

    private static func handleRun(_ args: [String]) async throws {
        guard let videoPath = positionalArg(args, index: 0) else {
            throw CLIError("Usage: liteclip-cli run <video> [--out <dir>] [--clips 3] [--length 15s|30s|60s|auto] [--min-sec 10] [--max-sec 20] [--style pop|pill|neon|minimal] [--aspect 9:16] [--focus <text>] [--no-reframe]")
        }
        let videoURL = URL(fileURLWithPath: videoPath)
        let outDirURL: URL
        if let out = flagValue(args, "--out") {
            outDirURL = URL(fileURLWithPath: out, isDirectory: true)
        } else {
            let base = videoURL.deletingPathExtension().lastPathComponent
            outDirURL = ModelRegistry.shared.exportsDirURL.appendingPathComponent("\(base)_shorts", isDirectory: true)
        }

        var config = PipelineConfig()
        if let n = flagValue(args, "--clips").flatMap(Int.init) { config.maxClips = n }
        if let l = flagValue(args, "--length") {
            guard let preset = ClipLengthPreset.parseCLI(l) else {
                throw CLIError("Unknown length preset '\(l)'. Supported: 15s, 30s, 60s, auto")
            }
            config.lengthPreset = preset
        }
        if let v = flagValue(args, "--min-sec").flatMap(Double.init) { config.minClipSeconds = v }
        if let v = flagValue(args, "--max-sec").flatMap(Double.init) { config.maxClipSeconds = v }
        if let s = flagValue(args, "--style"), let st = SubtitleStyle(rawValue: s) { config.subtitleStyle = st }
        if let a = flagValue(args, "--aspect"), let ar = AspectRatioPreset(rawValue: a) { config.aspectRatio = ar }
        if let rawLLM = flagValue(args, "--llm") ?? flagValue(args, "--gemma") {
            guard let parsed = ClipLLMOption.parseCLI(rawLLM) else {
                throw CLIError("Unknown LLM '\(rawLLM)'. Supported: gemma4-26b-a4b-gpu, gemma4-31b-gpu")
            }
            config.llmModel = parsed
        }
        if let f = flagValue(args, "--focus") { config.customFocusPrompt = f }
        if let fps = flagValue(args, "--fps").flatMap(Double.init) { config.reframeSampleFPS = fps }
        if args.contains("--no-reframe") { config.enableAutoReframe = false }

        let pipeline = LiteClipPipeline()
        let result = try await pipeline.runFullPipeline(
            videoURL: videoURL,
            outputDirectory: outDirURL,
            config: config
        ) { p in
            let backendTag = p.activeBackend.map { " [\($0.badgeLabel)]" } ?? ""
            fputs(String(format: "\r[%3.0f%%]%@ %@: %@                    ", p.fraction * 100, backendTag, p.stage.rawValue, p.message), stderr)
        }
        fputs("\n\n", stderr)

        // Save full manifest + transcript JSON for inspection
        try writeJSON(result, to: outDirURL.appendingPathComponent("manifest.json"))
        try writeJSON(result.transcript, to: outDirURL.appendingPathComponent("transcript.json"))

        print("LiteClip completed in \(String(format: "%.1fs", result.totalElapsedSeconds))")
        print("Hardware used: ASR=\(result.transcript.backend.badgeLabel) | LLM(\(config.llmModel.shortName))=\(result.gemmaBackend.badgeLabel) | Vision(RF-DETR)=\(result.visionBackend?.badgeLabel ?? "skipped")")
        print("Output folder: \(outDirURL.path)\n")

        for clip in result.clips {
            print("  #\(clip.rank) [Score \(clip.score)/100] \(clip.title)")
            print("     Range: \(clip.formattedRange) (\(clip.formattedDuration))")
            print("     Why: \(clip.reason)")
            if let mp4 = clip.exportedVideoPath {
                print("     Video: \(mp4)")
            }
            if let srt = clip.exportedSRTPath {
                print("     SRT:   \(srt)")
            }
            print("")
        }
    }

    // MARK: - CLI Arg Helpers

    private static func positionalArg(_ args: [String], index: Int) -> String? {
        var pos: [String] = []
        var i = 0
        let valueFlags: Set<String> = [
            "--out", "--srt", "--clips", "--length", "--min-sec", "--max-sec", "--style",
            "--aspect", "--gemma", "--llm", "--focus", "--start", "--end", "--fps",
            "--transcript", "--track", "--keywords", "--download", "--remove", "--delete"
        ]
        while i < args.count {
            let a = args[i]
            if valueFlags.contains(a) {
                i += 2
                continue
            }
            if a.hasPrefix("--") {
                i += 1
                continue
            }
            pos.append(a)
            i += 1
        }
        return index < pos.count ? pos[index] : nil
    }

    private static func flagValue(_ args: [String], _ flag: String) -> String? {
        guard let idx = args.firstIndex(of: flag), idx + 1 < args.count else { return nil }
        return args[idx + 1]
    }

    private static func writeJSON<T: Encodable>(_ value: T, to url: URL) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try enc.encode(value)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url, options: .atomic)
    }

    private static func printUsage() {
        print("""
        LiteClip CLI - On-device AI short video generator powered by LiteRT & Core AI (ANE + Metal GPU)

        Usage:
          liteclip-cli run <video> [options]          Full pipeline: Qwen3-ASR 0.6B (ANE) -> Gemma 4 (GPU) -> RF-DETR (ANE) -> render
          liteclip-cli models [options]               List, download, or remove on-device models
          liteclip-cli transcribe <video> [options]   Debug Stage 1: Qwen3-ASR 0.6B (ANE via Core AI)
          liteclip-cli analyze <transcript.json>      Debug Stage 2: Gemma 4 26B-A4B / 31B (Metal GPU) viral clip finder
          liteclip-cli track <video> [options]        Debug Stage 3: RF-DETR Nano 320 (ANE) active speaker reframing
          liteclip-cli render <video> [options]       Debug Stage 4: 9:16 crop + dynamic subtitle burn-in

        Model management (`liteclip-cli models`):
          --download-all         Download the default 3-model stack (Gemma 4 26B-A4B, Qwen3-ASR 0.6B ANE, RF-DETR Nano ANE)
          --download <model_id>  Download a specific model (gemma4-26b-a4b-gpu, gemma4-31b-gpu, qwen3-asr-0.6b-ane, rfdetr-nano-ane)
          --remove <model_id>    Remove a LiteClip-downloaded model and its compiled cache
          --remove-all           Remove all LiteClip-owned downloaded models and caches

        Common options for `run`:
          --out <dir>            Output directory for finished shorts and manifest.json
          --clips <n>            Max viral clips to generate (default: 3)
          --length <preset>      Target clip length preset: 15s | 30s | 60s | auto (default: 15s)
          --min-sec <sec>        Override min clip duration in seconds (default: 10)
          --max-sec <sec>        Override max clip duration in seconds (default: 20)
          --style <style>        Dynamic subtitle style: pop | pill | neon | minimal (default: pop)
          --aspect <ratio>       Output aspect: 9:16 | 4:5 | 1:1 | original (default: 9:16)
          --llm <id>             LLM for clip selection: gemma4-26b | gemma4-31b (default: gemma4-26b)
          --focus <text>         Optional editorial instructions for Gemma 4
          --no-reframe           Skip RF-DETR active speaker tracking (center crop)
          --fps <n>              Frame sampling rate for RF-DETR tracking (default: 4.0)
        """)
    }

    private struct CLIError: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { message }
    }
}
