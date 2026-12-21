import Foundation

public enum Qwen3ASRError: LocalizedError {
    case runtimeError(String)

    public var errorDescription: String? {
        switch self {
        case .runtimeError(let msg): return "Qwen3-ASR LiteRT error: \(msg)"
        }
    }
}

/// On-device multilingual speech-to-text using `litert-community/Qwen3-ASR-0.6B`
/// (`qwen3_asr_0.6b_5s_i8.litertlm`) running natively via LiteRT on Metal GPU (with automatic CPU fallback).
public final class Qwen3ASREngine: @unchecked Sendable {
    private let lock = NSLock()
    private var runner: Qwen3LiteRTASRRunner?
    private var loadedModelPath: String?

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        lock.lock()
        runner = nil
        loadedModelPath = nil
        lock.unlock()
    }

    public func ensureLoaded(
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (spec: LiteClipModelSpec, backend: HardwareBackend) {
        let spec = ModelRegistry.shared.preferredASRSpec()
        let modelFileURL = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
            progress?(frac * 0.75, msg)
        })

        lock.lock()
        if let existing = runner, loadedModelPath == modelFileURL.path {
            let backend = existing.activeBackend
            lock.unlock()
            return (spec, backend)
        }
        lock.unlock()

        progress?(0.82, "Loading Qwen3-ASR 0.6B via LiteRT (Metal GPU)...")
        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path
        let created = try await Task.detached(priority: .userInitiated) {
            try Qwen3LiteRTASRRunner(modelURL: modelFileURL, cacheDirPath: cacheDir)
        }.value

        lock.lock()
        runner = created
        loadedModelPath = modelFileURL.path
        lock.unlock()

        progress?(1.0, "Qwen3-ASR 0.6B ready on \(created.activeBackend.badgeLabel)")
        return (spec, created.activeBackend)
    }

    /// Transcribes a full video file into timed segments + energy-aligned word timings.
    public func transcribeVideo(
        at videoURL: URL,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> TranscriptResult {
        let startClock = CFAbsoluteTimeGetCurrent()
        let (spec, activeBackend) = try await ensureLoaded(progress: { frac, msg in
            progress?(frac * 0.15, msg)
        })

        lock.lock()
        let engine = runner
        lock.unlock()
        guard let engine else {
            throw Qwen3ASRError.runtimeError("Qwen3-ASR 0.6B LiteRT engine is not loaded.")
        }

        progress?(0.18, "Extracting 16 kHz mono audio...")
        let samples = try await VideoInspector.extractAudioPCM16kMono(from: videoURL)
        let totalDuration = Double(samples.count) / 16_000.0

        progress?(0.22, "Detecting speech intervals via energy VAD...")
        let windows = AudioVADChunker.chunkSpeechWindows(samples: samples, sampleRate: 16_000)

        var allSegments: [TranscriptSegment] = []
        var languageCounts: [String: Int] = [:]
        var nextSegmentID = 1

        // Fixed 5.0s encoder window with 3.5s stride (1.5s overlap) for continuous spans > 5.0s
        let windowSamples5s = Qwen3WhisperLogMel.windowSamples // 80,000 samples (5.0s)
        let strideSamples = 56_000                             // 3.5s stride -> 1.5s overlap

        let totalWindows = max(1, windows.count)
        for (idx, window) in windows.enumerated() {
            try Task.checkCancellation()
            let frac = 0.22 + 0.76 * (Double(idx) / Double(totalWindows))
            progress?(
                frac,
                "Transcribing on \(activeBackend.badgeLabel) window \(idx + 1)/\(totalWindows) (\(SRTFormatter.formatShortTimestamp(window.start)) - \(SRTFormatter.formatShortTimestamp(window.end)))..."
            )

            let startSample = max(0, min(samples.count, Int((window.start * 16_000.0).rounded())))
            let endSample = max(startSample, min(samples.count, Int((window.end * 16_000.0).rounded())))
            let spanCount = endSample - startSample
            guard spanCount >= 3200 else { continue } // >= 0.2s

            let spanSlice = samples[startSample..<endSample]
            var mergedText = ""
            var windowLanguage: String?

            if spanCount <= windowSamples5s + 800 {
                // Single 5.0s pass (zero overlap needed)
                let sliceEnd = min(endSample, startSample + windowSamples5s)
                let output = try await Task.detached(priority: .userInitiated) {
                    try engine.transcribeWindow5s(samples[startSample..<sliceEnd], maxOutputTokens: 128)
                }.value
                mergedText = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
                windowLanguage = output.language
            } else {
                // Overlapping 5.0s sliding windows across the pause-bounded speech span
                var subStarts: [Int] = []
                var cursor = startSample
                while cursor < endSample {
                    subStarts.append(cursor)
                    if cursor + windowSamples5s >= endSample {
                        break
                    }
                    let nextCursor = cursor + strideSamples
                    if endSample - nextCursor < 24_000 { // < 1.5s tail left -> anchor final 5.0s window to endSample
                        let tailStart = max(startSample, endSample - windowSamples5s)
                        if tailStart > cursor + 8_000 {
                            subStarts.append(tailStart)
                        }
                        break
                    }
                    cursor = nextCursor
                }

                for sStart in subStarts {
                    try Task.checkCancellation()
                    let sEnd = min(endSample, sStart + windowSamples5s)
                    guard sEnd - sStart >= 3200 else { continue }
                    let output = try await Task.detached(priority: .userInitiated) {
                        try engine.transcribeWindow5s(samples[sStart..<sEnd], maxOutputTokens: 128)
                    }.value
                    let piece = output.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    if let lang = output.language, !lang.isEmpty {
                        windowLanguage = windowLanguage ?? lang
                        languageCounts[lang, default: 0] += 1
                    }
                    guard !piece.isEmpty else { continue }
                    if mergedText.isEmpty {
                        mergedText = piece
                    } else {
                        mergedText = Self.mergeOverlappingTranscripts(mergedText, piece)
                    }
                }
            }

            let cleaned = mergedText.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !cleaned.isEmpty else { continue }

            if let lang = windowLanguage, !lang.isEmpty {
                languageCounts[lang, default: 0] += 1
            }

            // Refine each VAD window into crisp sentence-level subtitle cues with energy-aligned word timing
            let subCues = Self.splitIntoTimedSegments(
                text: cleaned,
                language: windowLanguage,
                windowStart: window.start,
                windowEnd: window.end,
                windowSamples: spanSlice,
                startingID: nextSegmentID
            )
            nextSegmentID += subCues.count
            allSegments.append(contentsOf: subCues)
        }

        let stitchedSegments = Self.stitchBrokenWindowSeams(allSegments)
        let dominantLanguage = languageCounts.max(by: { $0.value < $1.value })?.key
        let elapsed = CFAbsoluteTimeGetCurrent() - startClock
        progress?(1.0, String(format: "Transcribed %d segments on %@ in %.1fs (%.1fx RT)", stitchedSegments.count, activeBackend.badgeLabel, elapsed, totalDuration / max(0.1, elapsed)))

        return TranscriptResult(
            videoPath: videoURL.path,
            duration: totalDuration,
            language: dominantLanguage,
            segments: stitchedSegments,
            modelID: spec.id,
            backend: activeBackend,
            elapsedSeconds: elapsed
        )
    }

    // MARK: - Overlapping 5-Second Window Seam Merger

    /// Merges two consecutive overlapping 5-second ASR window transcripts by finding the longest
    /// matching anchor across the overlap region (tolerating up to 3 chopped/corrupted edge words
    /// right where the 5-second hard window boundary fell).
    public static func mergeOverlappingTranscripts(_ previous: String, _ next: String) -> String {
        let lhs = previous.trimmingCharacters(in: .whitespacesAndNewlines)
        let rhs = next.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !lhs.isEmpty else { return rhs }
        guard !rhs.isEmpty else { return lhs }

        // Handle space-less CJK transcripts at character granularity
        if isCJKHeavy(lhs) && isCJKHeavy(rhs) && !lhs.contains(" ") && !rhs.contains(" ") {
            return mergeOverlappingCJK(lhs, rhs)
        }

        let prevWords = splitOverlapWords(lhs)
        let nextWords = splitOverlapWords(rhs)
        guard !prevWords.isEmpty else { return rhs }
        guard !nextWords.isEmpty else { return lhs }

        let prevNorm = prevWords.map(normalizeWordForOverlap)
        let nextNorm = nextWords.map(normalizeWordForOverlap)

        let searchPrevStart = max(0, prevWords.count - 18)
        let maxNextStart = min(nextWords.count - 1, 6)
        let maxTailTrim = 3

        var bestPrevIdx = -1
        var bestNextIdx = -1
        var bestMatchLen = 0
        var bestScore = -1_000_000

        for pIdx in searchPrevStart..<prevWords.count {
            for nIdx in 0...maxNextStart {
                guard !prevNorm[pIdx].isEmpty && prevNorm[pIdx] == nextNorm[nIdx] else { continue }
                var len = 0
                while pIdx + len < prevWords.count &&
                      nIdx + len < nextWords.count &&
                      !prevNorm[pIdx + len].isEmpty &&
                      prevNorm[pIdx + len] == nextNorm[nIdx + len] {
                    len += 1
                }
                let tailTrim = prevWords.count - (pIdx + len)
                guard tailTrim <= maxTailTrim else { continue }

                // Require >= 2 matching words whenever either edge was trimmed, or >= 1 non-trivial word at exact boundary
                if tailTrim > 0 || nIdx > 0 {
                    guard len >= 2 else { continue }
                } else {
                    guard len >= 2 || prevNorm[pIdx].count >= 4 else { continue }
                }

                // Prefer longest anchor, then minimal edge trimming
                let score = len * 100 - tailTrim * 18 - nIdx * 12
                if score > bestScore || (score == bestScore && len > bestMatchLen) {
                    bestScore = score
                    bestMatchLen = len
                    bestPrevIdx = pIdx
                    bestNextIdx = nIdx
                }
            }
        }

        if bestPrevIdx >= 0 && bestNextIdx >= 0 {
            var merged = Array(prevWords[0..<bestPrevIdx])
            var rhsSlice = Array(nextWords[bestNextIdx...])
            // If the anchor word was lowercase mid-sentence in `prev` but capitalized because `next`
            // started a fresh window there, preserve `prev`'s natural lowercase form.
            if bestPrevIdx > 0, bestPrevIdx < prevWords.count,
               let firstPrevChar = prevWords[bestPrevIdx].first, firstPrevChar.isLowercase,
               let nextAnchor = rhsSlice.first,
               let firstNextChar = nextAnchor.first, firstNextChar.isUppercase,
               let secondNextChar = nextAnchor.dropFirst().first, secondNextChar.isLowercase,
               !nextAnchor.hasPrefix("I'") && nextAnchor != "I" {
                rhsSlice[0] = firstNextChar.lowercased() + nextAnchor.dropFirst()
            }
            merged.append(contentsOf: rhsSlice)
            return merged.joined(separator: " ")
        }

        return lhs + " " + rhs
    }

    /// Splits on whitespace and isolates em-dash / en-dash compound boundaries (e.g. `fees—that`)
    /// so punctuation-joined words still align cleanly across overlapping 5-second ASR windows.
    private static func splitOverlapWords(_ text: String) -> [String] {
        let separated = text
            .replacingOccurrences(of: "—", with: " - ")
            .replacingOccurrences(of: "–", with: " - ")
        return separated.split(whereSeparator: { $0.isWhitespace }).map(String.init)
    }

    private static func normalizeWordForOverlap(_ word: String) -> String {
        let stripped = word.trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.symbols))
        return stripped.lowercased()
    }

    private static func isCJKHeavy(_ text: String) -> Bool {
        let scalars = text.unicodeScalars
        guard !scalars.isEmpty else { return false }
        let cjk = scalars.filter { s in
            switch s.value {
            case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0x3040...0x30FF, 0xAC00...0xD7AF: return true
            default: return false
            }
        }.count
        return cjk * 3 >= scalars.count
    }

    private static func mergeOverlappingCJK(_ lhs: String, _ rhs: String) -> String {
        let pChars = Array(lhs)
        let nChars = Array(rhs)
        let searchStart = max(0, pChars.count - 24)
        let maxNStart = min(nChars.count - 1, 6)
        let maxTailTrim = 4

        var bestP = -1
        var bestN = -1
        var bestScore = -1_000_000

        for pIdx in searchStart..<pChars.count {
            for nIdx in 0...maxNStart {
                guard pChars[pIdx] == nChars[nIdx] else { continue }
                var len = 0
                while pIdx + len < pChars.count && nIdx + len < nChars.count && pChars[pIdx + len] == nChars[nIdx + len] {
                    len += 1
                }
                let tailTrim = pChars.count - (pIdx + len)
                guard tailTrim <= maxTailTrim, len >= 2 else { continue }
                let score = len * 100 - tailTrim * 15 - nIdx * 12
                if score > bestScore {
                    bestScore = score
                    bestP = pIdx
                    bestN = nIdx
                }
            }
        }
        if bestP >= 0 && bestN >= 0 {
            return String(pChars[0..<bestP]) + String(nChars[bestN...])
        }
        return lhs + rhs
    }

    // MARK: - Output Parsing

    internal struct ChunkOutput: Sendable {
        let language: String?
        let text: String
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

    // MARK: - Sentence Splitting & Energy-Guided Word Timing Alignment

    /// Splits a transcribed window into natural sentence-level segments, snapping internal
    /// sentence boundaries to real acoustic silence valleys inside the window so cuts never fall mid-word.
    public static func splitIntoTimedSegments(
        text: String,
        language: String?,
        windowStart: TimeInterval,
        windowEnd: TimeInterval,
        windowSamples: ArraySlice<Float>,
        startingID: Int
    ) -> [TranscriptSegment] {
        let (speechStartOffset, speechEndOffset) = AudioVADChunker.tightSpeechBounds(
            samples: windowSamples,
            sampleRate: 16_000
        )
        let activeStart = windowStart + speechStartOffset
        let activeEnd = max(activeStart + 0.25, min(windowEnd, windowStart + speechEndOffset))

        let sentences = splitSentences(text)
        guard !sentences.isEmpty else { return [] }

        let weights = sentences.map { Double(max(4, $0.count)) }
        let totalWeight = max(1.0, weights.reduce(0, +))
        let totalActiveDur = activeEnd - activeStart

        let energyCDF = AudioVADChunker.speechEnergyCDF(
            samples: windowSamples,
            sampleRate: 16_000,
            startOffset: speechStartOffset,
            endOffset: speechEndOffset
        )

        // Compute 20ms RMS envelope for acoustic-valley boundary snapping
        let rms20ms = AudioVADChunker.computeRMSEnvelope(samples: windowSamples, sampleRate: 16_000, frameMs: 20)

        // Estimate raw boundaries first, then snap each internal split to the nearest quiet acoustic valley
        var boundaries: [TimeInterval] = [activeStart]
        var cumWeight = 0.0
        for i in 0..<(sentences.count - 1) {
            cumWeight += weights[i]
            let frac = cumWeight / totalWeight
            let estimated = activeStart + mapFraction(frac, throughCDF: energyCDF, duration: totalActiveDur)
            let prevBound = boundaries[i]
            let minAllowed = prevBound + 0.35
            let maxAllowed = activeEnd - 0.35 * Double(sentences.count - 1 - i)

            if minAllowed < maxAllowed {
                let estOffset = estimated - windowStart
                let snappedOffset = AudioVADChunker.snapToQuietValley(
                    estimatedOffset: estOffset,
                    minOffset: max(speechStartOffset + 0.2, minAllowed - windowStart),
                    maxOffset: min(speechEndOffset - 0.2, maxAllowed - windowStart),
                    searchRadius: 1.25,
                    rms20ms: rms20ms
                )
                boundaries.append(windowStart + snappedOffset)
            } else {
                boundaries.append(max(prevBound + 0.25, min(activeEnd - 0.25, estimated)))
            }
        }
        boundaries.append(activeEnd)

        var segments: [TranscriptSegment] = []
        segments.reserveCapacity(sentences.count)
        for (i, sentence) in sentences.enumerated() {
            let segStart = boundaries[i]
            let segEnd = max(segStart + 0.25, boundaries[i + 1])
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
        let chars = Array(text)
        let abbrevSet: Set<String> = ["mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "st", "inc", "ltd", "e.g", "i.e"]

        for idx in chars.indices {
            let ch = chars[idx]
            current.append(ch)
            if terminators.contains(ch) {
                if ch == "." {
                    // Don't split decimals like "3.0"
                    let prevIsDigit = idx > 0 && chars[idx - 1].isNumber
                    let nextIsDigit = idx + 1 < chars.count && chars[idx + 1].isNumber
                    if prevIsDigit && nextIsDigit { continue }

                    // Don't split acronyms / initials like "U.S." or "A.I."
                    let prevIsLetter = idx > 0 && chars[idx - 1].isLetter
                    let prevPrevIsBoundary = idx < 2 || chars[idx - 2].isWhitespace || chars[idx - 2] == "."
                    if prevIsLetter && prevPrevIsBoundary { continue }

                    // Don't split common abbreviations like "Dr." or "vs."
                    let lastWord = current.dropLast().split(whereSeparator: { $0.isWhitespace }).last.map { $0.lowercased() } ?? ""
                    if abbrevSet.contains(lastWord) { continue }

                    // Only split on ASCII period if followed by whitespace, quote, or end-of-string
                    if idx + 1 < chars.count && !chars[idx + 1].isWhitespace && !["\"", "'", "”", ")", "]"].contains(chars[idx + 1]) {
                        continue
                    }
                }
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

    /// Stitches adjacent segments across VAD window seams when Qwen3-ASR inserted a fake period
    /// after a dangling continuation word (e.g. "how the." + "Private frontier labs...").
    internal static func stitchBrokenWindowSeams(_ segments: [TranscriptSegment]) -> [TranscriptSegment] {
        guard segments.count >= 2 else { return segments }
        let danglingWords: Set<String> = [
            "the", "a", "an", "to", "from", "of", "in", "on", "at", "by", "for", "with",
            "about", "and", "or", "but", "that", "which", "who", "as", "into", "through",
            "our", "their", "your", "my", "his", "her", "this", "these", "those",
            "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
            "will", "would", "can", "could", "should", "versus", "like", "very", "more"
        ]

        var out: [TranscriptSegment] = []
        out.reserveCapacity(segments.count)

        for seg in segments {
            if var prev = out.last {
                let gap = seg.startTime - prev.endTime
                let prevClean = prev.text.trimmingCharacters(in: .whitespacesAndNewlines)
                let endsWithFakePeriod = prevClean.hasSuffix(".") && !prevClean.hasSuffix("...")
                let lastToken = prevClean
                    .trimmingCharacters(in: CharacterSet.punctuationCharacters.union(.whitespacesAndNewlines))
                    .split(whereSeparator: { $0.isWhitespace })
                    .last
                    .map { $0.lowercased() } ?? ""
                let nextWords = seg.text
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                    .split(whereSeparator: { $0.isWhitespace })
                let nextFirstToken = nextWords.first
                    .map { $0.trimmingCharacters(in: CharacterSet.punctuationCharacters).lowercased() } ?? ""
                let nextStartsContinuation = ["or", "and", "but", "which", "that", "who", "where", "itself", "themselves", "ourselves", "myself", "yourself"].contains(nextFirstToken)
                    || (seg.text.trimmingCharacters(in: .whitespacesAndNewlines).first?.isLowercase ?? false)
                    || (nextWords.count <= 2 && ["right", "yeah", "exactly"].contains(nextFirstToken))

                let shouldStitch = gap <= 0.65 && (
                    !endsWithSentencePunctuation(prevClean)
                    || (endsWithFakePeriod && danglingWords.contains(lastToken))
                    || (endsWithFakePeriod && nextStartsContinuation && (prev.duration + seg.duration) <= 18.0)
                )

                if shouldStitch {
                    let strippedPrev = endsWithFakePeriod ? String(prevClean.dropLast()) : prevClean
                    var nextText = seg.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    // Lowercase first letter of stitched continuation if it's a normal word (not "I" or acronym)
                    if let first = nextText.first, first.isUppercase,
                       let second = nextText.dropFirst().first, second.isLowercase,
                       !nextText.hasPrefix("I ") && !nextText.hasPrefix("I'") {
                        nextText = first.lowercased() + nextText.dropFirst()
                    }
                    let combinedText = strippedPrev + " " + nextText
                    prev.endTime = max(prev.endTime, seg.endTime)
                    prev.text = combinedText
                    prev.words = prev.words + seg.words
                    out[out.count - 1] = prev
                    continue
                }
            }
            out.append(seg)
        }

        // Re-index IDs cleanly 1..N
        return out.enumerated().map { idx, seg in
            TranscriptSegment(
                id: idx + 1,
                startTime: seg.startTime,
                endTime: seg.endTime,
                text: seg.text,
                language: seg.language,
                words: seg.words
            )
        }
    }

    private static func endsWithSentencePunctuation(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "\"'”’)]"))
        guard let last = trimmed.last else { return false }
        return ".!?。！？".contains(last)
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

    /// Segments audio into pause-driven windows that cut cleanly on real spoken silences
    /// (`>= 300ms` pause once `>= 4.0s` of speech, or `>= 200ms` pause once `>= 7.5s`, hard cap `18.0s`).
    /// Cutting on true pauses keeps nearly every sentence aligned to ground-truth audio timestamps
    /// instead of mid-clause splits.
    public static func chunkSpeechWindows(
        samples: [Float],
        sampleRate: Int = 16_000,
        targetDuration: TimeInterval = 11.0,
        maxDuration: TimeInterval = 18.0
    ) -> [SpeechWindow] {
        let totalDuration = Double(samples.count) / Double(sampleRate)
        guard totalDuration > 0.2 else { return [] }
        if totalDuration <= maxDuration {
            return [SpeechWindow(start: 0, end: totalDuration)]
        }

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
        let noiseFloor = sortedRMS[min(sortedRMS.count - 1, Int(Double(sortedRMS.count) * 0.12))]
        let speechRef = sortedRMS[min(sortedRMS.count - 1, Int(Double(sortedRMS.count) * 0.85))]
        let silenceThresh = max(0.003, noiseFloor + (speechRef - noiseFloor) * 0.12)

        func isQuiet(_ f: Int) -> Bool {
            f >= 0 && f < frameCount && rms[f] < silenceThresh
        }

        var windows: [SpeechWindow] = []
        var cursorFrame = 0
        let minCleanPauseFrames = Int(4.0 * 20.0)  // 4.0s before accepting a >= 300ms pause
        let minShortPauseFrames = Int(7.5 * 20.0)  // 7.5s before accepting a >= 200ms pause
        let targetFrames = Int(targetDuration * 20.0)
        let maxFrames = Int(maxDuration * 20.0)

        while cursorFrame < frameCount {
            var speechStart = cursorFrame
            while speechStart < frameCount && rms[speechStart] < silenceThresh {
                speechStart += 1
            }
            if speechStart >= frameCount { break }
            speechStart = max(cursorFrame, speechStart - 3) // 150ms lead-in

            let remaining = frameCount - speechStart
            if remaining <= maxFrames {
                windows.append(SpeechWindow(
                    start: Double(speechStart) * 0.05,
                    end: totalDuration
                ))
                break
            }

            let searchEnd = min(frameCount - 1, speechStart + maxFrames)
            var chosenCut: Int? = nil

            // Priority 1: Cut cleanly in the middle of the first genuine spoken pause (>= 300ms after 4.0s,
            // or >= 200ms after 7.5s). This aligns window edges directly to real sentence breaks!
            var f = speechStart + minCleanPauseFrames
            while f <= searchEnd {
                if isQuiet(f) {
                    var runEnd = f
                    while runEnd + 1 <= searchEnd && isQuiet(runEnd + 1) {
                        runEnd += 1
                    }
                    let runLen = runEnd - f + 1
                    let elapsedFrames = f - speechStart
                    if runLen >= 6 || (elapsedFrames >= minShortPauseFrames && runLen >= 4) {
                        chosenCut = f + runLen / 2
                        break
                    }
                    f = runEnd + 1
                } else {
                    f += 1
                }
            }

            // Priority 2: If speaker talked non-stop for maxDuration without a clean pause,
            // cut at the quietest 300ms valley in [6.0s, maxDuration]
            let finalCut: Int
            if let c = chosenCut {
                finalCut = c
            } else {
                let valleyStart = min(searchEnd, speechStart + Int(6.0 * 20.0))
                var bestCut = min(searchEnd, speechStart + targetFrames)
                var bestScore = Float.greatestFiniteMagnitude
                for cand in valleyStart...searchEnd {
                    let lo = max(0, cand - 2)
                    let hi = min(frameCount - 1, cand + 3)
                    var avgEnergy: Float = 0
                    for k in lo...hi { avgEnergy += rms[k] }
                    avgEnergy /= Float(hi - lo + 1)

                    let distFromTarget = abs(Float(cand - (speechStart + targetFrames))) / Float(maxFrames)
                    let score = avgEnergy * 20.0 + distFromTarget * 0.02
                    if score < bestScore {
                        bestScore = score
                        bestCut = cand
                    }
                }
                finalCut = bestCut
            }

            let startSec = Double(speechStart) * 0.05
            let endSec = min(totalDuration, Double(finalCut) * 0.05)
            if endSec - startSec >= 0.3 {
                windows.append(SpeechWindow(start: startSec, end: endSec))
            }
            cursorFrame = max(speechStart + 20, finalCut)
        }

        return windows.isEmpty ? [SpeechWindow(start: 0, end: min(totalDuration, maxDuration))] : windows
    }

    public static func computeRMSEnvelope(
        samples: ArraySlice<Float>,
        sampleRate: Int = 16_000,
        frameMs: Int = 20
    ) -> [Float] {
        let frameSize = max(1, (sampleRate * frameMs) / 1000)
        let frameCount = samples.count / frameSize
        guard frameCount > 0 else { return [] }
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
        return rms
    }

    /// Snaps an estimated sentence split offset (seconds within a VAD window) to the quietest
    /// 180ms acoustic valley within `±searchRadius` so sentence cues align with real spoken pauses.
    public static func snapToQuietValley(
        estimatedOffset: TimeInterval,
        minOffset: TimeInterval,
        maxOffset: TimeInterval,
        searchRadius: TimeInterval = 1.25,
        rms20ms: [Float]
    ) -> TimeInterval {
        let loSec = max(minOffset, estimatedOffset - searchRadius)
        let hiSec = min(maxOffset, estimatedOffset + searchRadius)
        guard !rms20ms.isEmpty, loSec < hiSec else {
            return max(minOffset, min(maxOffset, estimatedOffset))
        }

        let loFrame = max(0, min(rms20ms.count - 1, Int((loSec / 0.02).rounded())))
        let hiFrame = max(loFrame, min(rms20ms.count - 1, Int((hiSec / 0.02).rounded())))
        let estFrame = Int((estimatedOffset / 0.02).rounded())
        let radiusFrames = max(1, Int((searchRadius / 0.02).rounded()))

        var bestFrame = max(loFrame, min(hiFrame, estFrame))
        var bestScore = Float.greatestFiniteMagnitude
        for f in loFrame...hiFrame {
            // 180ms (9 x 20ms) centered average energy
            let a = max(0, f - 4)
            let b = min(rms20ms.count - 1, f + 4)
            var avg: Float = 0
            for k in a...b { avg += rms20ms[k] }
            avg /= Float(b - a + 1)

            let normDist = Float(abs(f - estFrame)) / Float(radiusFrames)
            let score = avg * 14.0 + normDist * 0.03
            if score < bestScore {
                bestScore = score
                bestFrame = f
            }
        }
        return Double(bestFrame) * 0.02
    }

    /// Finds tight speech start/end offsets inside a single VAD window using percentile thresholds
    /// (immune to loud laughs/spikes) with generous tail padding so quiet trailing words aren't clipped.
    public static func tightSpeechBounds(
        samples: ArraySlice<Float>,
        sampleRate: Int = 16_000
    ) -> (startOffset: TimeInterval, endOffset: TimeInterval) {
        let totalDur = Double(samples.count) / Double(sampleRate)
        let rms = computeRMSEnvelope(samples: samples, sampleRate: sampleRate, frameMs: 20)
        let frameCount = rms.count
        guard frameCount >= 4 else { return (0, totalDur) }

        let sorted = rms.sorted()
        let noiseFloor = sorted[min(frameCount - 1, Int(Double(frameCount) * 0.10))]
        let speechLevel = sorted[min(frameCount - 1, Int(Double(frameCount) * 0.75))]
        let thresh = max(0.0025, noiseFloor + (speechLevel - noiseFloor) * 0.10)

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
        let startSec = max(0, Double(max(0, firstSpeech - 5)) * 0.02)     // 100ms lead-in
        let endSec = min(totalDur, Double(min(frameCount, lastSpeech + 11)) * 0.02) // 220ms tail-out
        return (startSec, max(startSec + 0.2, endSec))
    }

    /// Refines a clip's `[clipStart, clipEnd]` directly against the real 16 kHz audio waveform so:
    /// 1. Audio never cuts off mid-word at the end (extends to the real end-of-sentence pause, bounded so it never enters the next sentence).
    /// 2. If `clipEnd` bled slightly past a pause into the first word of the next sentence, pulls back cleanly into the pause.
    /// 3. If `clipStart` landed mid-word, steps back cleanly to the preceding breath/pause.
    public static func refineClipBounds(
        samples: [Float],
        sampleRate: Int = 16_000,
        windowOrigin: TimeInterval,
        clipStart: TimeInterval,
        clipEnd: TimeInterval,
        videoDuration: TimeInterval,
        maxEndExtension: TimeInterval = 1.4
    ) -> (start: TimeInterval, end: TimeInterval) {
        let rms = computeRMSEnvelope(samples: samples[...], sampleRate: sampleRate, frameMs: 20)
        let n = rms.count
        guard n >= 20 else { return (clipStart, clipEnd) }

        let sorted = rms.sorted()
        let noiseFloor = sorted[min(n - 1, Int(Double(n) * 0.10))]
        let speechLevel = sorted[min(n - 1, Int(Double(n) * 0.80))]
        let silenceThresh = max(0.003, noiseFloor + (speechLevel - noiseFloor) * 0.12)

        func frameIndex(for absTime: TimeInterval) -> Int {
            let rel = absTime - windowOrigin
            return max(0, min(n - 1, Int((rel / 0.02).rounded())))
        }
        func absTime(for frame: Int) -> TimeInterval {
            max(0, min(videoDuration, windowOrigin + Double(frame) * 0.02))
        }
        func isQuietRun(at startFrame: Int, length: Int) -> Bool {
            guard startFrame >= 0 && startFrame + length <= n else { return false }
            var quietCount = 0
            for f in startFrame..<(startFrame + length) {
                if rms[f] < silenceThresh { quietCount += 1 }
            }
            return quietCount >= (length - 1)
        }
        func localMaxRMS(around center: Int, halfWidth: Int) -> Float {
            let lo = max(0, center - halfWidth)
            let hi = min(n - 1, center + halfWidth)
            var m: Float = 0
            for f in lo...hi { if rms[f] > m { m = rms[f] } }
            return m
        }

        // --- 1. Refine clipEnd ---
        var refinedEnd = clipEnd
        let endFrame = frameIndex(for: clipEnd)
        let speakingAtEnd = localMaxRMS(around: endFrame, halfWidth: 4) >= silenceThresh

        // Check if there is a clear >= 220ms pause just BEFORE clipEnd (within [-0.90s, -0.18s])
        // followed by only a brief trailing bleed into the start of the next sentence.
        var pulledBackToPause = false
        let backLo = max(0, endFrame - 45)  // -0.90s
        let backHi = max(backLo, endFrame - 9) // -0.18s
        if backHi > backLo + 11 {
            // Scan backward for the latest >= 220ms (11 frames) quiet pause
            for pEnd in stride(from: backHi, through: backLo + 11, by: -1) {
                let pStart = pEnd - 11
                if isQuietRun(at: pStart, length: 11) {
                    // Only pull back if there was real speech AFTER this pause (i.e. bleed into next sentence)
                    let tailFramesAfterPause = endFrame - pEnd
                    let hasBleedSpeech = localMaxRMS(around: min(n - 1, pEnd + max(1, tailFramesAfterPause / 2)), halfWidth: max(2, tailFramesAfterPause / 2)) >= silenceThresh
                    if hasBleedSpeech && tailFramesAfterPause <= 32 { // <= 0.64s bleed
                        // Place cut cleanly inside the silence (140ms after the previous sentence ended)
                        let cutFrame = min(pEnd, pStart + 7)
                        refinedEnd = absTime(for: cutFrame)
                        pulledBackToPause = true
                        break
                    }
                }
            }
        }

        if !pulledBackToPause {
            let maxExtFrames = max(5, Int((maxEndExtension / 0.02).rounded()))
            if speakingAtEnd {
                // Speaker is still finishing the final word at clipEnd -> scan forward up to `maxEndExtension`
                // for the first >= 160ms (8 frames) silence pause.
                let fwdLimit = min(n - 8, endFrame + maxExtFrames)
                var foundPause = false
                if endFrame < fwdLimit {
                    for f in endFrame...fwdLimit {
                        if isQuietRun(at: f, length: 8) {
                            // Leave 160ms (8 frames) natural decay after the final syllable
                            refinedEnd = absTime(for: min(n - 1, f + 8))
                            foundPause = true
                            break
                        }
                    }
                }
                if !foundPause {
                    // Fallback: pick the quietest 160ms valley in [clipEnd + 0.06s, clipEnd + maxEndExtension]
                    let vLo = min(n - 1, endFrame + 3)
                    let vHi = min(n - 1, endFrame + maxExtFrames)
                    if vLo < vHi {
                        var bestF = vLo
                        var bestE = Float.greatestFiniteMagnitude
                        for f in vLo...vHi {
                            let a = max(0, f - 4)
                            let b = min(n - 1, f + 4)
                            var avg: Float = 0
                            for k in a...b { avg += rms[k] }
                            avg /= Float(b - a + 1)
                            if avg < bestE {
                                bestE = avg
                                bestF = f
                            }
                        }
                        refinedEnd = absTime(for: bestF)
                    }
                }
            } else {
                // Already in silence at clipEnd: ensure at least 140ms of breathing room after last syllable
                // without stepping into the next spoken phrase
                var lastActive = endFrame
                while lastActive > max(0, endFrame - 20) && rms[lastActive] < silenceThresh {
                    lastActive -= 1
                }
                let idealEndFrame = min(n - 1, lastActive + 8) // 160ms decay
                if idealEndFrame > endFrame {
                    // Verify we don't step onto new speech
                    if localMaxRMS(around: idealEndFrame, halfWidth: 1) < silenceThresh {
                        refinedEnd = absTime(for: idealEndFrame)
                    }
                }
            }
        }

        // --- 2. Refine clipStart ---
        var refinedStart = clipStart
        let startFrame = frameIndex(for: clipStart)
        let speakingBeforeStart = localMaxRMS(around: max(0, startFrame - 3), halfWidth: 3) >= silenceThresh
        let speakingAtStart = localMaxRMS(around: startFrame, halfWidth: 3) >= silenceThresh

        if speakingBeforeStart && speakingAtStart {
            // Landed mid-word at clipStart -> step backward up to 0.85s (42 frames) to preceding silence
            let backLimit = max(0, startFrame - 42)
            for f in stride(from: startFrame - 2, through: backLimit, by: -1) {
                if isQuietRun(at: max(0, f - 5), length: 6) {
                    // Start 80ms (4 frames) before speech resumes
                    refinedStart = absTime(for: max(0, f - 2))
                    break
                }
            }
        }

        refinedStart = max(0, min(videoDuration - 1.0, refinedStart))
        refinedEnd = max(refinedStart + 2.0, min(videoDuration, refinedEnd))
        return (refinedStart, refinedEnd)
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
