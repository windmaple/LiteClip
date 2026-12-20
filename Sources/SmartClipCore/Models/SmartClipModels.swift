import Foundation
import CoreGraphics

// MARK: - Hardware Backend Badges

public enum HardwareBackend: String, Codable, Sendable {
    case ane = "ANE"
    case gpu = "Metal GPU"
    case cpu = "CPU"

    public var badgeLabel: String { rawValue }
}

// MARK: - Transcript & Word Timings

public struct WordTiming: Codable, Hashable, Sendable {
    public let word: String
    public let startTime: TimeInterval
    public let endTime: TimeInterval

    public init(word: String, startTime: TimeInterval, endTime: TimeInterval) {
        self.word = word
        self.startTime = startTime
        self.endTime = endTime
    }
}

public struct TranscriptSegment: Identifiable, Codable, Hashable, Sendable {
    public let id: Int
    public var startTime: TimeInterval
    public var endTime: TimeInterval
    public var text: String
    public var language: String?
    public var words: [WordTiming]

    public init(
        id: Int,
        startTime: TimeInterval,
        endTime: TimeInterval,
        text: String,
        language: String? = nil,
        words: [WordTiming] = []
    ) {
        self.id = id
        self.startTime = startTime
        self.endTime = endTime
        self.text = text
        self.language = language
        self.words = words
    }

    public var duration: TimeInterval { max(0, endTime - startTime) }
}

public struct TranscriptResult: Codable, Sendable {
    public let videoPath: String
    public let duration: TimeInterval
    public let language: String?
    public let segments: [TranscriptSegment]
    public let modelID: String
    public let backend: HardwareBackend
    public let elapsedSeconds: Double

    public init(
        videoPath: String,
        duration: TimeInterval,
        language: String?,
        segments: [TranscriptSegment],
        modelID: String,
        backend: HardwareBackend,
        elapsedSeconds: Double
    ) {
        self.videoPath = videoPath
        self.duration = duration
        self.language = language
        self.segments = segments
        self.modelID = modelID
        self.backend = backend
        self.elapsedSeconds = elapsedSeconds
    }

    public var realTimeFactor: Double {
        guard elapsedSeconds > 0 else { return 0 }
        return duration / elapsedSeconds
    }
}

// MARK: - Viral Clip Discovery (Gemma 4)

public struct ViralityBreakdown: Codable, Hashable, Sendable {
    public let hook: Int
    public let flow: Int
    public let engagement: Int
    public let shareability: Int

    public init(hook: Int, flow: Int, engagement: Int, shareability: Int) {
        self.hook = max(0, min(100, hook))
        self.flow = max(0, min(100, flow))
        self.engagement = max(0, min(100, engagement))
        self.shareability = max(0, min(100, shareability))
    }
}

public struct ViralClipCandidate: Identifiable, Codable, Hashable, Sendable {
    public let id: UUID
    public var rank: Int
    public var title: String
    public var hook: String
    public var reason: String
    public var score: Int
    public var breakdown: ViralityBreakdown
    public var startTime: TimeInterval
    public var endTime: TimeInterval
    public var highlightKeywords: [String]
    public var segments: [TranscriptSegment]
    public var cropTrack: CropTrack?
    public var exportedVideoPath: String?
    public var exportedSRTPath: String?

    public init(
        id: UUID = UUID(),
        rank: Int,
        title: String,
        hook: String,
        reason: String,
        score: Int,
        breakdown: ViralityBreakdown,
        startTime: TimeInterval,
        endTime: TimeInterval,
        highlightKeywords: [String] = [],
        segments: [TranscriptSegment] = [],
        cropTrack: CropTrack? = nil,
        exportedVideoPath: String? = nil,
        exportedSRTPath: String? = nil
    ) {
        self.id = id
        self.rank = rank
        self.title = title
        self.hook = hook
        self.reason = reason
        self.score = max(0, min(100, score))
        self.breakdown = breakdown
        self.startTime = startTime
        self.endTime = endTime
        self.highlightKeywords = highlightKeywords
        self.segments = segments
        self.cropTrack = cropTrack
        self.exportedVideoPath = exportedVideoPath
        self.exportedSRTPath = exportedSRTPath
    }

    public var duration: TimeInterval { max(0, endTime - startTime) }

    public var formattedRange: String {
        "\(SRTFormatter.formatShortTimestamp(startTime)) - \(SRTFormatter.formatShortTimestamp(endTime))"
    }

    public var formattedDuration: String {
        let sec = Int(duration.rounded())
        return "\(sec)s"
    }

    public var safeFileSlug: String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_ "))
        let filtered = title.unicodeScalars.filter { allowed.contains($0) }
        let raw = String(String.UnicodeScalarView(filtered))
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: " ", with: "_")
        let compact = raw.split(separator: "_").prefix(6).joined(separator: "_")
        return compact.isEmpty ? "clip_\(rank)" : String(compact.prefix(48))
    }
}

// MARK: - Active Speaker / Subject Reframing Track (RF-DETR Nano ANE)

public struct PersonDetection: Codable, Hashable, Sendable {
    /// Normalized [0, 1] bounding box in source video coordinates
    public let minX: Double
    public let minY: Double
    public let maxX: Double
    public let maxY: Double
    public let score: Float

    public init(minX: Double, minY: Double, maxX: Double, maxY: Double, score: Float) {
        self.minX = minX
        self.minY = minY
        self.maxX = maxX
        self.maxY = maxY
        self.score = score
    }

    public var centerX: Double { (minX + maxX) * 0.5 }
    public var centerY: Double { (minY + maxY) * 0.5 }
    public var width: Double { max(0, maxX - minX) }
    public var height: Double { max(0, maxY - minY) }
    public var area: Double { width * height }
}

public struct CropKeyframe: Codable, Hashable, Sendable {
    /// Time in seconds relative to clip start (0 ... clipDuration)
    public let time: TimeInterval
    /// Normalized horizontal crop center [0, 1] in source frame width
    public let centerX: Double
    /// Confidence of subject detection at this sample
    public let confidence: Float
    /// True when a camera shot cut occurred immediately before this keyframe
    public let isCut: Bool

    public init(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool = false) {
        self.time = time
        self.centerX = max(0, min(1, centerX))
        self.confidence = confidence
        self.isCut = isCut
    }
}

public struct CropTrack: Codable, Hashable, Sendable {
    public let clipStart: TimeInterval
    public let clipEnd: TimeInterval
    public let keyframes: [CropKeyframe]
    public let modelID: String
    public let backend: HardwareBackend
    public let isFullyAccelerated: Bool
    public let averageLatencyMs: Double

    public init(
        clipStart: TimeInterval,
        clipEnd: TimeInterval,
        keyframes: [CropKeyframe],
        modelID: String,
        backend: HardwareBackend,
        isFullyAccelerated: Bool,
        averageLatencyMs: Double
    ) {
        self.clipStart = clipStart
        self.clipEnd = clipEnd
        self.keyframes = keyframes
        self.modelID = modelID
        self.backend = backend
        self.isFullyAccelerated = isFullyAccelerated
        self.averageLatencyMs = averageLatencyMs
    }

    /// Evaluates smoothly interpolated crop centerX at relative time `t` (seconds from clip start).
    /// Respects shot cuts by snapping instead of interpolating across a cut boundary.
    public func centerX(atRelativeTime t: TimeInterval) -> Double {
        guard !keyframes.isEmpty else { return 0.5 }
        if keyframes.count == 1 { return keyframes[0].centerX }
        if t <= keyframes[0].time { return keyframes[0].centerX }
        if t >= keyframes[keyframes.count - 1].time { return keyframes[keyframes.count - 1].centerX }

        // Binary search for bracketing keyframes
        var low = 0
        var high = keyframes.count - 1
        while low + 1 < high {
            let mid = (low + high) / 2
            if keyframes[mid].time <= t {
                low = mid
            } else {
                high = mid
            }
        }
        let a = keyframes[low]
        let b = keyframes[high]
        if b.isCut {
            // Instant camera cut at the midpoint or exact boundary
            return t < b.time ? a.centerX : b.centerX
        }
        let span = b.time - a.time
        guard span > 1e-6 else { return b.centerX }
        let rawFrac = max(0.0, min(1.0, (t - a.time) / span))
        // Smoothstep easing for gentle camera motion
        let frac = rawFrac * rawFrac * (3.0 - 2.0 * rawFrac)
        return a.centerX + (b.centerX - a.centerX) * frac
    }
}

// MARK: - Subtitle & Output Styles

public enum SubtitleStyle: String, CaseIterable, Identifiable, Codable, Sendable {
    case viralPop = "pop"
    case karaokePill = "pill"
    case neonGlow = "neon"
    case minimalClean = "minimal"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .viralPop: return "Viral Pop"
        case .karaokePill: return "Karaoke Pill"
        case .neonGlow: return "Neon Glow"
        case .minimalClean: return "Minimal Clean"
        }
    }

    public var subtitleDescription: String {
        switch self {
        case .viralPop: return "Bold uppercase + neon green active word pop + keyword accents"
        case .karaokePill: return "Vibrant rounded highlight pill tracking each spoken word"
        case .neonGlow: return "High-contrast cyan/yellow active word glow"
        case .minimalClean: return "Clean bold captions with subtle gold active word tint"
        }
    }

    public var uppercase: Bool {
        switch self {
        case .viralPop, .neonGlow: return true
        case .karaokePill, .minimalClean: return false
        }
    }

    public var maxWordsPerChunk: Int {
        switch self {
        case .viralPop: return 4
        case .karaokePill: return 5
        case .neonGlow: return 4
        case .minimalClean: return 6
        }
    }
}

public enum AspectRatioPreset: String, CaseIterable, Identifiable, Codable, Sendable {
    case vertical9x16 = "9:16"
    case portrait4x5 = "4:5"
    case square1x1 = "1:1"
    case original = "original"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .vertical9x16: return "9:16 Shorts / Reels"
        case .portrait4x5: return "4:5 Portrait"
        case .square1x1: return "1:1 Square"
        case .original: return "Original"
        }
    }

    public func outputSize(for sourceSize: CGSize) -> CGSize {
        switch self {
        case .vertical9x16: return CGSize(width: 1080, height: 1920)
        case .portrait4x5: return CGSize(width: 1080, height: 1350)
        case .square1x1: return CGSize(width: 1080, height: 1080)
        case .original:
            let w = Int(sourceSize.width) & ~1
            let h = Int(sourceSize.height) & ~1
            return CGSize(width: max(320, w), height: max(320, h))
        }
    }

    public var aspectRatio: Double? {
        switch self {
        case .vertical9x16: return 9.0 / 16.0
        case .portrait4x5: return 4.0 / 5.0
        case .square1x1: return 1.0
        case .original: return nil
        }
    }
}

public enum ClipLLMOption: String, CaseIterable, Identifiable, Codable, Sendable {
    case gemma4E2BANE4k = "gemma4-e2b-ane-4k"
    case gemma4E2BANE32k = "gemma4-e2b-ane-32k"
    case gemma4E2BGPU = "gemma4-e2b-gpu"
    case gemma4_26B_A4B_GPU = "gemma4-26b-a4b-gpu"
    case qwen4_35B_A3B_Q2_GPU = "qwen4-35b-a3b-q2-gpu"
    case qwen4_35B_A3B_Q3_GPU = "qwen4-35b-a3b-q3-gpu"
    case qwen4_35B_A3B_Q4_GPU = "qwen4-35b-a3b-q4-gpu"

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .gemma4E2BANE4k: return "Gemma 4 E2B (ANE 4K)"
        case .gemma4E2BANE32k: return "Gemma 4 E2B (ANE 32K)"
        case .gemma4E2BGPU: return "Gemma 4 E2B (Metal GPU)"
        case .gemma4_26B_A4B_GPU: return "Gemma 4 26B-A4B (Metal GPU)"
        case .qwen4_35B_A3B_Q2_GPU: return "Qwen4 35B-A3B Q2 (GPU · 16GB+)"
        case .qwen4_35B_A3B_Q3_GPU: return "Qwen4 35B-A3B Q3 (GPU · 24GB+)"
        case .qwen4_35B_A3B_Q4_GPU: return "Qwen4 35B-A3B Q4 (GPU · 32GB+)"
        }
    }

    public var shortName: String {
        switch self {
        case .gemma4E2BANE4k: return "Gemma 4 E2B"
        case .gemma4E2BANE32k: return "Gemma 4 E2B 32K"
        case .gemma4E2BGPU: return "Gemma 4 E2B"
        case .gemma4_26B_A4B_GPU: return "Gemma 4 26B-A4B"
        case .qwen4_35B_A3B_Q2_GPU: return "Qwen4 35B-A3B Q2"
        case .qwen4_35B_A3B_Q3_GPU: return "Qwen4 35B-A3B Q3"
        case .qwen4_35B_A3B_Q4_GPU: return "Qwen4 35B-A3B Q4"
        }
    }

    public var preferredBackend: HardwareBackend {
        switch self {
        case .gemma4E2BANE4k, .gemma4E2BANE32k:
            return ModelRegistry.supportsAppleCoreAIANE ? .ane : .gpu
        case .gemma4E2BGPU, .gemma4_26B_A4B_GPU, .qwen4_35B_A3B_Q2_GPU, .qwen4_35B_A3B_Q3_GPU, .qwen4_35B_A3B_Q4_GPU:
            return .gpu
        }
    }

    public var maxTokens: Int {
        switch self {
        case .gemma4E2BANE4k: return 4096
        case .gemma4E2BANE32k: return 16384
        case .gemma4E2BGPU: return 8192
        case .gemma4_26B_A4B_GPU: return 16384
        case .qwen4_35B_A3B_Q2_GPU, .qwen4_35B_A3B_Q3_GPU, .qwen4_35B_A3B_Q4_GPU: return 16384
        }
    }

    public var maxPromptChars: Int {
        switch self {
        case .gemma4E2BANE4k: return 7_500
        case .gemma4E2BANE32k: return 28_000
        case .gemma4E2BGPU: return 16_000
        case .gemma4_26B_A4B_GPU: return 36_000
        case .qwen4_35B_A3B_Q2_GPU, .qwen4_35B_A3B_Q3_GPU, .qwen4_35B_A3B_Q4_GPU: return 36_000
        }
    }

    public var supportsSpeculativeDecoding: Bool {
        switch self {
        case .gemma4E2BANE4k, .gemma4E2BANE32k, .gemma4_26B_A4B_GPU:
            return true
        case .gemma4E2BGPU, .qwen4_35B_A3B_Q2_GPU, .qwen4_35B_A3B_Q3_GPU, .qwen4_35B_A3B_Q4_GPU:
            return false
        }
    }

    public var isQwen4: Bool {
        switch self {
        case .qwen4_35B_A3B_Q2_GPU, .qwen4_35B_A3B_Q3_GPU, .qwen4_35B_A3B_Q4_GPU:
            return true
        default:
            return false
        }
    }

    /// Parses canonical IDs as well as convenient CLI aliases (e.g. `4k`, `32k`, `26b`, `e27b`, `qwen4`, `qwen4-q3`).
    public static func parseCLI(_ raw: String) -> ClipLLMOption? {
        let key = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let exact = ClipLLMOption(rawValue: key) { return exact }
        switch key {
        case "4k", "e2b", "gemma4", "gemma4-e2b", "gemma4-4k":
            return .gemma4E2BANE4k
        case "32k", "e2b-32k", "gemma4-32k":
            return .gemma4E2BANE32k
        case "e2b-gpu", "gemma4-gpu":
            return .gemma4E2BGPU
        case "26b", "26b-a4b", "gemma4-26b", "gemma4-26b-a4b", "27b", "e27b", "gemma4-27b", "gemma4-e27b":
            return .gemma4_26B_A4B_GPU
        case "qwen4-q2", "qwen4-35b-q2", "qwen4-35b-a3b-q2":
            return .qwen4_35B_A3B_Q2_GPU
        case "qwen4", "qwen4-35b", "qwen4-35b-a3b", "qwen4-q3", "qwen4-35b-q3", "qwen4-35b-a3b-q3":
            return .qwen4_35B_A3B_Q3_GPU
        case "qwen4-q4", "qwen4-35b-q4", "qwen4-35b-a3b-q4":
            return .qwen4_35B_A3B_Q4_GPU
        default:
            return nil
        }
    }
}

// MARK: - Pipeline Configuration & Progress

public struct PipelineConfig: Codable, Sendable {
    public var maxClips: Int
    public var minClipSeconds: Double
    public var maxClipSeconds: Double
    public var subtitleStyle: SubtitleStyle
    public var aspectRatio: AspectRatioPreset
    public var enableAutoReframe: Bool
    public var reframeSampleFPS: Double
    public var llmModel: ClipLLMOption
    public var customFocusPrompt: String
    public var exportAllImmediately: Bool

    public init(
        maxClips: Int = 3,
        minClipSeconds: Double = 15,
        maxClipSeconds: Double = 60,
        subtitleStyle: SubtitleStyle = .viralPop,
        aspectRatio: AspectRatioPreset = .vertical9x16,
        enableAutoReframe: Bool = true,
        reframeSampleFPS: Double = 2.0,
        llmModel: ClipLLMOption = ModelRegistry.supportsAppleCoreAIANE ? .gemma4E2BANE4k : .gemma4E2BGPU,
        customFocusPrompt: String = "",
        exportAllImmediately: Bool = true
    ) {
        self.maxClips = max(1, min(10, maxClips))
        self.minClipSeconds = max(5, minClipSeconds)
        self.maxClipSeconds = max(self.minClipSeconds + 5, maxClipSeconds)
        self.subtitleStyle = subtitleStyle
        self.aspectRatio = aspectRatio
        self.enableAutoReframe = enableAutoReframe
        self.reframeSampleFPS = max(0.5, min(6.0, reframeSampleFPS))
        self.llmModel = llmModel
        self.customFocusPrompt = customFocusPrompt
        self.exportAllImmediately = exportAllImmediately
    }
}

public enum PipelineStage: String, Sendable {
    case idle = "Idle"
    case preparingModels = "Preparing Models"
    case extractingAudio = "Extracting Audio"
    case transcribing = "Transcribing (Qwen3-ASR GPU)"
    case analyzingClips = "Finding Viral Clips (LLM)"
    case reframing = "Auto-Reframing Speakers (RF-DETR ANE)"
    case rendering = "Rendering Shorts & Dynamic Subtitles"
    case completed = "Completed"
    case failed = "Failed"
}

public struct PipelineProgress: Sendable {
    public let stage: PipelineStage
    public let fraction: Double
    public let message: String
    public let activeBackend: HardwareBackend?

    public init(stage: PipelineStage, fraction: Double, message: String, activeBackend: HardwareBackend? = nil) {
        self.stage = stage
        self.fraction = max(0, min(1, fraction))
        self.message = message
        self.activeBackend = activeBackend
    }
}

public struct VideoMetadata: Codable, Sendable {
    public let path: String
    public let duration: TimeInterval
    public let width: Int
    public let height: Int
    public let frameRate: Float
    public let fileSizeBytes: Int64

    public init(path: String, duration: TimeInterval, width: Int, height: Int, frameRate: Float, fileSizeBytes: Int64) {
        self.path = path
        self.duration = duration
        self.width = width
        self.height = height
        self.frameRate = frameRate
        self.fileSizeBytes = fileSizeBytes
    }

    public var size: CGSize { CGSize(width: width, height: height) }
    public var formattedDuration: String { SRTFormatter.formatShortTimestamp(duration) }
    public var formattedResolution: String { "\(width)x\(height)" }
    public var formattedFileSize: String {
        ByteCountFormatter.string(fromByteCount: fileSizeBytes, countStyle: .file)
    }
}

// MARK: - SRT & Timestamp Formatting Utilities

public enum SRTFormatter {
    public static func formatShortTimestamp(_ seconds: TimeInterval) -> String {
        let clamped = max(0, seconds)
        let totalSecs = Int(clamped.rounded(.down))
        let hours = totalSecs / 3600
        let mins = (totalSecs % 3600) / 60
        let secs = totalSecs % 60
        if hours > 0 {
            return String(format: "%d:%02d:%02d", hours, mins, secs)
        }
        return String(format: "%02d:%02d", mins, secs)
    }

    public static func formatSRTTimestamp(_ seconds: TimeInterval) -> String {
        let clamped = max(0, seconds)
        let totalMillis = Int((clamped * 1000.0).rounded())
        let hours = totalMillis / 3_600_000
        let mins = (totalMillis % 3_600_000) / 60_000
        let secs = (totalMillis % 60_000) / 1000
        let millis = totalMillis % 1000
        return String(format: "%02d:%02d:%02d,%03d", hours, mins, secs, millis)
    }

    public static func exportSRT(segments: [TranscriptSegment], timeOffset: TimeInterval = 0) -> String {
        var lines: [String] = []
        for (idx, seg) in segments.enumerated() {
            let start = max(0, seg.startTime - timeOffset)
            let end = max(start + 0.1, seg.endTime - timeOffset)
            lines.append("\(idx + 1)")
            lines.append("\(formatSRTTimestamp(start)) --> \(formatSRTTimestamp(end))")
            lines.append(seg.text.trimmingCharacters(in: .whitespacesAndNewlines))
            lines.append("")
        }
        return lines.joined(separator: "\n")
    }

    /// Clean residual special tokens emitted by ASR models.
    public static func cleanASRText(_ text: String) -> String {
        var cleaned = text
        while let openRange = cleaned.range(of: "<|"),
              let closeRange = cleaned.range(of: "|>", range: openRange.upperBound..<cleaned.endIndex) {
            cleaned.removeSubrange(openRange.lowerBound..<closeRange.upperBound)
        }
        cleaned = cleaned
            .replacingOccurrences(of: "<asr_text>", with: "")
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
        while cleaned.contains("  ") {
            cleaned = cleaned.replacingOccurrences(of: "  ", with: " ")
        }
        return cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Tokenizes a text string into displayable words (handling both space-delimited languages and CJK).
    public static func tokenizeForDynamicCaptions(_ text: String) -> [String] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }

        // Detect CJK-heavy text without spaces
        let cjkCount = trimmed.unicodeScalars.filter { isCJK($0) }.count
        if cjkCount > trimmed.count / 3 && !trimmed.contains(" ") {
            // Group CJK characters into readable 2-3 char rhythm units, keeping punctuation attached
            var units: [String] = []
            var buffer = ""
            for ch in trimmed {
                let isPunct = ch.isPunctuation
                if isPunct {
                    if !buffer.isEmpty {
                        buffer.append(ch)
                        units.append(buffer)
                        buffer = ""
                    } else if !units.isEmpty {
                        units[units.count - 1].append(ch)
                    }
                } else {
                    buffer.append(ch)
                    if buffer.count >= 2 {
                        units.append(buffer)
                        buffer = ""
                    }
                }
            }
            if !buffer.isEmpty {
                units.append(buffer)
            }
            return units
        }

        return trimmed
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
    }

    private static func isCJK(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0x3040...0x30FF, 0xAC00...0xD7AF:
            return true
        default:
            return false
        }
    }

    /// Synthesizes character-weight / syllable-weighted word timings across [startTime, endTime]
    /// (with slight punctuation pause weighting) when an ASR model produces segment-level text.
    public static func synthesizeWordTimings(
        text: String,
        startTime: TimeInterval,
        endTime: TimeInterval
    ) -> [WordTiming] {
        let tokens = tokenizeForDynamicCaptions(text)
        guard !tokens.isEmpty else { return [] }
        let span = max(0.15, endTime - startTime)

        let weights: [Double] = tokens.map { tok in
            let coreLen = max(1, tok.filter { $0.isLetter || $0.isNumber }.count)
            var w = Double(coreLen) + 1.2
            if let last = tok.last, ".!?。！？".contains(last) {
                w += 2.2
            } else if let last = tok.last, ",;:，；：".contains(last) {
                w += 1.0
            }
            return w
        }
        let totalWeight = max(1.0, weights.reduce(0, +))

        var cursor = startTime
        var result: [WordTiming] = []
        result.reserveCapacity(tokens.count)
        for (i, tok) in tokens.enumerated() {
            let dur = span * (weights[i] / totalWeight)
            let next = (i == tokens.count - 1) ? endTime : min(endTime, cursor + dur)
            result.append(WordTiming(word: tok, startTime: cursor, endTime: max(cursor + 0.04, next)))
            cursor = next
        }
        return result
    }
}
