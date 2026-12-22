import Foundation

public enum Gemma4AnalyzerError: LocalizedError {
    case emptyTranscript
    case runtimeError(String)

    public var errorDescription: String? {
        switch self {
        case .emptyTranscript: return "Cannot analyze viral clips: transcript is empty."
        case .runtimeError(let msg): return "Gemma 4 LiteRT-LM error: \(msg)"
        }
    }
}

private struct LLMWorkerRequest: Codable {
    struct PromptPair: Codable {
        let system: String
        let user: String
    }

    let modelPath: String
    let cacheDir: String
    let maxTokens: Int
    let enableMTP: Bool
    let maxOutputTokens: Int
    let prompts: [PromptPair]
}

private struct LLMWorkerResponse: Codable {
    let actualMaxTokens: Int
    let replies: [String]
}

private final class StderrProgressCollector: @unchecked Sendable {
    private let lock = NSLock()
    private var partialLine = ""
    private var tail: [String] = []
    private let onProgress: (@Sendable (Double, String) -> Void)?

    init(onProgress: (@Sendable (Double, String) -> Void)?) {
        self.onProgress = onProgress
    }

    func append(_ data: Data) {
        guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
        let updates: [(Double, String)] = lock.withLock {
            partialLine += chunk
            let lines = partialLine.components(separatedBy: "\n")
            partialLine = lines.last ?? ""
            var parsed: [(Double, String)] = []
            for line in lines.dropLast() {
                if line.hasPrefix("LITECLIP_PROGRESS ") {
                    let rest = line.dropFirst("LITECLIP_PROGRESS ".count)
                    if let spaceIdx = rest.firstIndex(of: " "),
                       let frac = Double(rest[..<spaceIdx]) {
                        let msg = String(rest[rest.index(after: spaceIdx)...])
                        parsed.append((frac, msg))
                    }
                } else if !line.trimmingCharacters(in: .whitespaces).isEmpty {
                    tail.append(line)
                    if tail.count > 20 { tail.removeFirst() }
                }
            }
            return parsed
        }
        for (frac, msg) in updates {
            onProgress?(frac, msg)
        }
    }

    func joinedTail() -> String {
        lock.withLock { tail.joined(separator: "\n") }
    }
}

/// On-device viral clip discovery, virality scoring, hook generation, and keyword extraction
/// powered by `litert-community/gemma-4-31B-it-litert-lm` via the official `LiteRTLM` Swift SDK
/// running in the isolated `liteclip-llm` helper process (Metal GPU + MTP speculative decoding).
public final class Gemma4ClipAnalyzer: @unchecked Sendable {
    private let lock = NSLock()
    private var activeProcess: Process?
    private var activeBackend: HardwareBackend = .gpu

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        let proc = lock.withLock { () -> Process? in
            let p = activeProcess
            activeProcess = nil
            return p
        }
        if let proc, proc.isRunning {
            proc.terminate()
        }
    }

    public func ensureLoaded(
        option: ClipLLMOption = .gemma4_31B_GPU,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (spec: LiteClipModelSpec, backend: HardwareBackend) {
        let spec = ModelRegistry.shared.spec(for: option)
        _ = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
            progress?(frac * 0.9, msg)
        })
        _ = try Self.locateWorkerExecutable()
        progress?(1.0, "\(spec.displayName) ready on \(activeBackend.badgeLabel)")
        return (spec, activeBackend)
    }

    /// Last raw text emitted by the LLM (useful for CLI debugging and diagnosing parse fallbacks).
    public var lastRawModelOutput: String = ""

    /// Discovers top viral short clips from `transcript` using the selected on-device LiteRT-LM LLM.
    public func findViralClips(
        in transcript: TranscriptResult,
        config: PipelineConfig,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (clips: [ViralClipCandidate], backend: HardwareBackend, elapsedSeconds: Double) {
        guard !transcript.segments.isEmpty else {
            throw Gemma4AnalyzerError.emptyTranscript
        }
        let startClock = CFAbsoluteTimeGetCurrent()
        let spec = ModelRegistry.shared.spec(for: config.llmModel)
        let modelURL = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
            progress?(frac * 0.15, msg)
        })
        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path
        let backend: HardwareBackend = .gpu

        let windows = Self.partitionSegmentsIntoWindows(transcript.segments, maxChars: config.llmModel.maxPromptChars)
        let totalWindows = max(1, windows.count)
        let clipsWanted = Self.clipsWantedPerWindow(maxClips: config.maxClips, totalWindows: totalWindows)

        let promptPairs: [LLMWorkerRequest.PromptPair] = windows.map { segSlice in
            let (sys, usr) = Self.buildClipDiscoveryPrompt(
                segments: segSlice,
                videoDuration: transcript.duration,
                clipsWanted: clipsWanted,
                minSec: config.minClipSeconds,
                maxSec: config.maxClipSeconds,
                customFocus: config.customFocusPrompt
            )
            return LLMWorkerRequest.PromptPair(system: sys, user: usr)
        }

        let workerRequest = LLMWorkerRequest(
            modelPath: modelURL.path,
            cacheDir: cacheDir,
            maxTokens: config.llmModel.maxTokens,
            enableMTP: config.llmModel.supportsSpeculativeDecoding,
            maxOutputTokens: 2048,
            prompts: promptPairs
        )

        let response = try await runWorker(request: workerRequest) { frac, msg in
            progress?(0.15 + frac * 0.82, msg)
        }

        var rawCandidates: [ViralClipCandidate] = []
        for rawReply in response.replies {
            self.lastRawModelOutput = rawReply
            let parsed = Self.parseClipCandidatesJSON(
                rawReply,
                allSegments: transcript.segments,
                videoDuration: transcript.duration,
                minSec: config.minClipSeconds,
                maxSec: config.maxClipSeconds
            )
            rawCandidates.append(contentsOf: parsed)
        }

        // Deduplicate overlapping windows, sort by virality score, and cap to config.maxClips
        var finalClips = Self.deduplicateAndRank(
            rawCandidates,
            maxClips: config.maxClips
        )

        // If the video is very short or the model returned fewer valid clips than needed,
        // guarantee at least 1 well-framed clip covering the strongest spoken segment.
        if finalClips.isEmpty {
            finalClips = [
                Self.makeFallbackClip(
                    segments: transcript.segments,
                    videoDuration: transcript.duration,
                    maxSec: config.maxClipSeconds
                )
            ]
        }

        // Attach clipped segments + re-rank 1..N
        for i in finalClips.indices {
            finalClips[i].rank = i + 1
            finalClips[i].segments = Self.extractSegmentsForClip(
                allSegments: transcript.segments,
                startTime: finalClips[i].startTime,
                endTime: finalClips[i].endTime
            )
        }

        let elapsed = CFAbsoluteTimeGetCurrent() - startClock
        progress?(1.0, String(format: "Found %d viral clips via %@ (%@) in %.1fs", finalClips.count, spec.displayName, backend.badgeLabel, elapsed))
        return (finalClips, backend, elapsed)
    }

    // MARK: - Isolated LiteRTLM Helper Execution

    public func generate(
        systemPrompt: String,
        userPrompt: String,
        maxOutputTokens: Int = 1024,
        enableSpeculative: Bool = true
    ) async throws -> String {
        let spec = ModelRegistry.shared.spec(for: .gemma4_31B_GPU)
        let modelURL = try await ModelRegistry.shared.ensureModel(spec)
        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path
        let req = LLMWorkerRequest(
            modelPath: modelURL.path,
            cacheDir: cacheDir,
            maxTokens: ClipLLMOption.gemma4_31B_GPU.maxTokens,
            enableMTP: enableSpeculative,
            maxOutputTokens: maxOutputTokens,
            prompts: [LLMWorkerRequest.PromptPair(system: systemPrompt, user: userPrompt)]
        )
        let resp = try await runWorker(request: req, progress: nil)
        return resp.replies.first ?? ""
    }

    private func runWorker(
        request: LLMWorkerRequest,
        progress: (@Sendable (Double, String) -> Void)?
    ) async throws -> LLMWorkerResponse {
        let workerURL = try Self.locateWorkerExecutable()
        let requestData = try JSONEncoder().encode(request)

        return try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) { [self] in
                let proc = Process()
                proc.executableURL = workerURL
                let stdinPipe = Pipe()
                let stdoutPipe = Pipe()
                let stderrPipe = Pipe()
                proc.standardInput = stdinPipe
                proc.standardOutput = stdoutPipe
                proc.standardError = stderrPipe

                let collector = StderrProgressCollector(onProgress: progress)
                stderrPipe.fileHandleForReading.readabilityHandler = { handle in
                    collector.append(handle.availableData)
                }

                self.lock.withLock { self.activeProcess = proc }
                defer {
                    stderrPipe.fileHandleForReading.readabilityHandler = nil
                    self.lock.withLock {
                        if self.activeProcess === proc { self.activeProcess = nil }
                    }
                }

                try proc.run()
                stdinPipe.fileHandleForWriting.write(requestData)
                try? stdinPipe.fileHandleForWriting.close()

                let outData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()

                if Task.isCancelled {
                    throw CancellationError()
                }
                guard proc.terminationStatus == 0 else {
                    let tail = collector.joinedTail()
                    throw Gemma4AnalyzerError.runtimeError(
                        "liteclip-llm exited with status \(proc.terminationStatus): \(tail)"
                    )
                }
                return try JSONDecoder().decode(LLMWorkerResponse.self, from: outData)
            }.value
        } onCancel: {
            self.unload()
        }
    }

    private static func locateWorkerExecutable() throws -> URL {
        let fm = FileManager.default
        var candidates: [URL] = []

        if let mainExec = Bundle.main.executableURL {
            candidates.append(mainExec.deletingLastPathComponent().appendingPathComponent("liteclip-llm"))
        }
        let arg0URL = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL
        candidates.append(arg0URL.deletingLastPathComponent().appendingPathComponent("liteclip-llm"))

        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        candidates.append(cwd.appendingPathComponent("LiteClip.app/Contents/MacOS/liteclip-llm"))
        candidates.append(cwd.appendingPathComponent(".build/release/liteclip-llm"))
        candidates.append(cwd.appendingPathComponent(".build/debug/liteclip-llm"))

        for url in candidates {
            if fm.isExecutableFile(atPath: url.path) {
                return url
            }
        }
        throw Gemma4AnalyzerError.runtimeError(
            "Could not locate `liteclip-llm` helper binary. Rebuild LiteClip via `./build_app.sh` or `swift build`."
        )
    }

    // MARK: - Prompt Engineering & Robust Parsing

    public static func buildClipDiscoveryPrompt(
        segments: [TranscriptSegment],
        videoDuration: TimeInterval,
        clipsWanted: Int,
        minSec: Double,
        maxSec: Double,
        customFocus: String
    ) -> (system: String, user: String) {
        let effectiveMin = min(minSec, max(5.0, videoDuration * 0.6))
        let effectiveMax = min(maxSec, max(effectiveMin + 2.0, videoDuration))

        let system = """
        You are an expert viral short-form video editor specializing in YouTube Shorts, TikTok, and Instagram Reels.
        Read the timestamped transcript and select ONLY the top \(clipsWanted) most compelling, self-contained viral short clips.
        Do NOT echo or list all transcript segments. Return ONLY a valid JSON array of \(clipsWanted) clip object(s), with no markdown fences and no extra text.
        Each clip must span between \(Int(effectiveMin)) and \(Int(effectiveMax)) seconds (combining multiple consecutive transcript lines into one complete story or insight).
        ALWAYS start on the beginning of a complete sentence and end on the completion of a full sentence - never start or end mid-sentence.

        Required JSON array format:
        [
          {
            "start": 120.5,
            "end": 158.0,
            "title": "Catchy viral title (<= 55 chars, same language as transcript)",
            "hook": "Punchy 1-sentence opening hook",
            "reason": "Brief explanation of why viewers will watch to the end and share",
            "score": 92,
            "hook_score": 95,
            "flow_score": 90,
            "engagement_score": 91,
            "shareability_score": 92,
            "keywords": ["word1", "word2", "word3"]
          }
        ]
        """

        var lines: [String] = []
        lines.reserveCapacity(segments.count)
        for seg in segments {
            let s = String(format: "%.1f", seg.startTime)
            let e = String(format: "%.1f", seg.endTime)
            lines.append("\(s)s-\(e)s | \(seg.text)")
        }

        var userParts: [String] = [
            "Select up to \(clipsWanted) non-overlapping viral short clip(s), each \(Int(effectiveMin))s to \(Int(effectiveMax))s long (video total: \(String(format: "%.1f", videoDuration))s). Output ONLY the JSON array of selected clips."
        ]
        let focus = customFocus.trimmingCharacters(in: .whitespacesAndNewlines)
        if !focus.isEmpty {
            userParts.append("Editorial focus: \(focus)")
        }
        userParts.append("Transcript:\n" + lines.joined(separator: "\n"))
        userParts.append("JSON array of the top \(clipsWanted) viral clip(s):")

        return (system, userParts.joined(separator: "\n\n"))
    }

    /// Computes how many candidate clips to request from each transcript window so multi-window
    /// long videos always produce enough candidates to satisfy `maxClips` after deduplication.
    public static func clipsWantedPerWindow(maxClips: Int, totalWindows: Int) -> Int {
        let clampedMax = max(1, maxClips)
        guard totalWindows > 1 else { return clampedMax }
        let fairShare = Int(ceil(Double(clampedMax) / Double(totalWindows)))
        return max(2, min(clampedMax, fairShare + 1))
    }

    public static func partitionSegmentsIntoWindows(
        _ segments: [TranscriptSegment],
        maxChars: Int
    ) -> [[TranscriptSegment]] {
        guard !segments.isEmpty else { return [] }
        var windows: [[TranscriptSegment]] = []
        var current: [TranscriptSegment] = []
        var currentChars = 0

        for seg in segments {
            let lineLen = seg.text.count + 16
            if !current.isEmpty && currentChars + lineLen > maxChars {
                windows.append(current)
                // Keep 3 segments of overlap so viral moments across window seams aren't split
                let overlap = Array(current.suffix(3))
                current = overlap
                currentChars = overlap.reduce(0) { $0 + $1.text.count + 16 }
            }
            current.append(seg)
            currentChars += lineLen
        }
        if !current.isEmpty {
            windows.append(current)
        }
        return windows
    }

    public static func parseClipCandidatesJSON(
        _ rawContent: String,
        allSegments: [TranscriptSegment],
        videoDuration: TimeInterval,
        minSec: Double,
        maxSec: Double
    ) -> [ViralClipCandidate] {
        var cleaned = rawContent.trimmingCharacters(in: .whitespacesAndNewlines)
        for marker in ["</think>", "<thought|>", "<channel|>"] {
            if let r = cleaned.range(of: marker, options: .backwards) {
                cleaned = String(cleaned[r.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }

        // Extract clip dictionary array robustly:
        // 1) Top-level JSON array [...]
        // 2) Wrapped object {"clips": [...]} / {"highlights": [...]} / single clip object {...}
        // 3) Truncated array salvage (extract all complete {...} objects if output hit token cap)
        let rawArray: [[String: Any]] = Self.extractClipDictionaries(from: cleaned)
        guard !rawArray.isEmpty else {
            return []
        }

        let effectiveMin = min(minSec, max(4.0, videoDuration * 0.5))
        var candidates: [ViralClipCandidate] = []

        for item in rawArray {
            guard let rawStart = extractDouble(item["start"] ?? item["start_time"]),
                  let rawEnd = extractDouble(item["end"] ?? item["end_time"]) else {
                continue
            }

            // Snap to clean sentence-complete segment boundaries so audio never starts or ends mid-sentence
            var start = snapStart(rawStart, in: allSegments)
            var end = snapEndToCompleteSentence(rawEnd, minEnd: start + 3.0, in: allSegments)
            start = max(0, min(videoDuration - 1.0, start))
            end = max(start + 3.0, min(videoDuration, end))

            // Enforce clip length bounds around [effectiveMin, maxSec] WITHOUT ever chopping mid-sentence
            if end - start > maxSec + 4.0 {
                end = snapEndToCompleteSentence(
                    start + maxSec,
                    minEnd: start + effectiveMin,
                    maxEnd: min(videoDuration, start + maxSec + 6.0),
                    in: allSegments
                )
                end = min(videoDuration, max(start + 3.0, end))
            }
            if end - start < effectiveMin && videoDuration >= effectiveMin {
                end = min(videoDuration, snapEndToCompleteSentence(start + effectiveMin, minEnd: start + effectiveMin, in: allSegments))
                if end - start < effectiveMin {
                    start = max(0, snapStart(end - effectiveMin, in: allSegments))
                }
            }

            let title = ((item["title"] as? String) ?? "Viral Highlight")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let hook = ((item["hook"] as? String) ?? title)
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let reason = ((item["reason"] as? String) ?? "High-retention moment with strong opening hook.")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let score = extractInt(item["score"]) ?? 82
            let breakdown = ViralityBreakdown(
                hook: extractInt(item["hook_score"]) ?? min(100, score + 3),
                flow: extractInt(item["flow_score"]) ?? score,
                engagement: extractInt(item["engagement_score"]) ?? max(50, score - 2),
                shareability: extractInt(item["shareability_score"]) ?? max(50, score - 4)
            )
            let keywords = (item["keywords"] as? [String] ?? item["highlight_keywords"] as? [String] ?? [])
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }

            candidates.append(
                ViralClipCandidate(
                    rank: candidates.count + 1,
                    title: title.isEmpty ? "Viral Highlight" : title,
                    hook: hook,
                    reason: reason,
                    score: score,
                    breakdown: breakdown,
                    startTime: start,
                    endTime: end,
                    highlightKeywords: keywords
                )
            )
        }
        return candidates
    }

    public static func deduplicateAndRank(
        _ candidates: [ViralClipCandidate],
        maxClips: Int
    ) -> [ViralClipCandidate] {
        let sorted = candidates.sorted { a, b in
            if a.score != b.score { return a.score > b.score }
            return a.startTime < b.startTime
        }
        var selected: [ViralClipCandidate] = []
        for cand in sorted {
            let overlaps = selected.contains { existing in
                let interStart = max(existing.startTime, cand.startTime)
                let interEnd = min(existing.endTime, cand.endTime)
                let overlap = max(0, interEnd - interStart)
                let minDur = max(1.0, min(existing.duration, cand.duration))
                return (overlap / minDur) > 0.45
            }
            if !overlaps {
                selected.append(cand)
                if selected.count >= maxClips { break }
            }
        }
        return selected
    }

    public static func extractSegmentsForClip(
        allSegments: [TranscriptSegment],
        startTime: TimeInterval,
        endTime: TimeInterval
    ) -> [TranscriptSegment] {
        var result: [TranscriptSegment] = []
        var nextID = 1
        for seg in allSegments {
            let interStart = max(startTime, seg.startTime)
            let interEnd = min(endTime, seg.endTime)
            let overlap = interEnd - interStart
            guard overlap > 0.15 else { continue }
            // Skip barely-touched edge segments (< 40% overlap and < 1.2s) so un-spoken trailing sentences
            // never appear in the subtitles.
            let segDur = max(0.2, seg.duration)
            if (overlap / segDur) < 0.40 && overlap < 1.2 {
                continue
            }
            let clippedStart = interStart
            let clippedEnd = interEnd
            let words = seg.words.filter { $0.endTime > startTime && $0.startTime < endTime }
                .map { w in
                    WordTiming(
                        word: w.word,
                        startTime: max(0, w.startTime - startTime),
                        endTime: max(0.04, min(endTime - startTime, w.endTime - startTime))
                    )
                }
            let effectiveWords = words.isEmpty
                ? SRTFormatter.synthesizeWordTimings(
                    text: seg.text,
                    startTime: clippedStart - startTime,
                    endTime: clippedEnd - startTime
                )
                : words
            result.append(
                TranscriptSegment(
                    id: nextID,
                    startTime: max(0, clippedStart - startTime),
                    endTime: max(0.1, clippedEnd - startTime),
                    text: seg.text,
                    language: seg.language,
                    words: effectiveWords
                )
            )
            nextID += 1
        }
        return result
    }

    private static func extractClipDictionaries(from cleaned: String) -> [[String: Any]] {
        // 1. Direct JSON array [...]
        if let start = cleaned.firstIndex(of: "["),
           let end = cleaned.lastIndex(of: "]"),
           start <= end,
           let data = String(cleaned[start...end]).data(using: .utf8),
           let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]],
           !arr.isEmpty {
            return arr
        }

        // 2. Wrapped object {"clips": [...]} or single clip object {...}
        if let start = cleaned.firstIndex(of: "{"),
           let end = cleaned.lastIndex(of: "}"),
           start <= end,
           let data = String(cleaned[start...end]).data(using: .utf8),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            for key in ["clips", "highlights", "results", "shorts", "items"] {
                if let nested = obj[key] as? [[String: Any]], !nested.isEmpty {
                    return nested
                }
            }
            if obj["start"] != nil || obj["start_time"] != nil {
                return [obj]
            }
        }

        // 3. Salvage complete top-level {...} objects even if the trailing array bracket was truncated
        var salvaged: [[String: Any]] = []
        var depth = 0
        var inString = false
        var escaped = false
        var objStart: String.Index?

        for idx in cleaned.indices {
            let ch = cleaned[idx]
            if inString {
                if escaped {
                    escaped = false
                } else if ch == "\\" {
                    escaped = true
                } else if ch == "\"" {
                    inString = false
                }
                continue
            }
            if ch == "\"" {
                inString = true
            } else if ch == "{" {
                if depth == 0 { objStart = idx }
                depth += 1
            } else if ch == "}" {
                if depth > 0 {
                    depth -= 1
                    if depth == 0, let s = objStart {
                        let slice = String(cleaned[s...idx])
                        if let data = slice.data(using: .utf8),
                           let dict = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                           (dict["start"] != nil || dict["start_time"] != nil) {
                            salvaged.append(dict)
                        }
                        objStart = nil
                    }
                }
            }
        }
        return salvaged
    }

    private static func makeFallbackClip(
        segments: [TranscriptSegment],
        videoDuration: TimeInterval,
        maxSec: Double
    ) -> ViralClipCandidate {
        let start = segments.first?.startTime ?? 0
        let targetEnd = min(videoDuration, start + maxSec)
        let end = snapEndToCompleteSentence(targetEnd, minEnd: 0, maxEnd: nil, in: segments)
        let firstLine = segments.first?.text ?? "Featured Highlight"
        let shortTitle = String(firstLine.prefix(52))
        return ViralClipCandidate(
            rank: 1,
            title: shortTitle,
            hook: firstLine,
            reason: "Auto-selected opening highlight with complete spoken arc.",
            score: 80,
            breakdown: ViralityBreakdown(hook: 82, flow: 80, engagement: 79, shareability: 78),
            startTime: start,
            endTime: max(start + 3.0, min(videoDuration, end)),
            highlightKeywords: []
        )
    }

    private static func endsSentence(_ text: String) -> Bool {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "\"'”’)]"))
        guard let last = trimmed.last else { return false }
        return ".!?。！？".contains(last)
    }

    private static func snapStart(_ t: TimeInterval, in segments: [TranscriptSegment]) -> TimeInterval {
        guard !segments.isEmpty else { return t }
        guard let nearestIdx = segments.indices.min(by: { abs(segments[$0].startTime - t) < abs(segments[$1].startTime - t) }) else {
            return t
        }
        guard abs(segments[nearestIdx].startTime - t) <= 4.0 else { return t }

        // If this segment is a mid-sentence fragment (previous segment didn't end a sentence),
        // prefer the next clean sentence start if it is close (within 3.0s).
        if nearestIdx > 0 && !endsSentence(segments[nearestIdx - 1].text) {
            if nearestIdx + 1 < segments.count,
               endsSentence(segments[nearestIdx].text),
               (segments[nearestIdx + 1].startTime - segments[nearestIdx].startTime) <= 3.0 {
                return segments[nearestIdx + 1].startTime
            }
        }
        return segments[nearestIdx].startTime
    }

    private static func isTruePauseAfter(index: Int, in segments: [TranscriptSegment]) -> Bool {
        guard index >= 0 && index < segments.count else { return false }
        if index == segments.count - 1 { return true }
        return (segments[index + 1].startTime - segments[index].endTime) >= 0.05
    }

    private static func snapEndToCompleteSentence(
        _ target: TimeInterval,
        minEnd: TimeInterval,
        maxEnd: TimeInterval? = nil,
        in segments: [TranscriptSegment]
    ) -> TimeInterval {
        guard !segments.isEmpty else { return target }

        let upperBound = maxEnd ?? Double.greatestFiniteMagnitude

        // 1. Strongly prefer complete sentence-ending segments that ALSO land on a ground-truth VAD pause
        // (guaranteed exact acoustic ending with real silence before the next sentence!).
        let truePauseSentenceEnders = segments.indices.filter { idx in
            let seg = segments[idx]
            return endsSentence(seg.text)
                && isTruePauseAfter(index: idx, in: segments)
                && seg.endTime >= minEnd - 0.5
                && seg.endTime <= upperBound + 4.0
        }
        if let bestIdx = truePauseSentenceEnders.min(by: { abs(segments[$0].endTime - target) < abs(segments[$1].endTime - target) }),
           abs(segments[bestIdx].endTime - target) <= 7.5 {
            return segments[bestIdx].endTime
        }

        // 2. Next, prefer any complete sentence-ending segment inside [minEnd, upperBound] closest to `target`
        let sentenceEnders = segments.filter { seg in
            endsSentence(seg.text) && seg.endTime >= minEnd - 0.5 && seg.endTime <= upperBound
        }
        if let best = sentenceEnders.min(by: { abs($0.endTime - target) < abs($1.endTime - target) }),
           abs(best.endTime - target) <= 8.0 {
            return best.endTime
        }

        // 3. Otherwise snap to nearest segment boundary and extend forward 1-2 segments if needed to finish the sentence
        guard let nearestIdx = segments.indices.min(by: { abs(segments[$0].endTime - target) < abs(segments[$1].endTime - target) }) else {
            return target
        }
        var chosenIdx = nearestIdx
        if !endsSentence(segments[chosenIdx].text) {
            for lookahead in (chosenIdx + 1)..<min(segments.count, chosenIdx + 3) {
                let candidateEnd = segments[lookahead].endTime
                if candidateEnd > upperBound + 4.0 { break }
                if endsSentence(segments[lookahead].text) {
                    chosenIdx = lookahead
                    break
                }
            }
        }
        return segments[chosenIdx].endTime
    }

    private static func extractDouble(_ any: Any?) -> Double? {
        if let d = any as? Double { return d }
        if let i = any as? Int { return Double(i) }
        if let n = any as? NSNumber { return n.doubleValue }
        if let s = any as? String {
            let trimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            if let direct = Double(trimmed) { return direct }
            // Support MM:SS or HH:MM:SS if model emits formatted timestamps
            let parts = trimmed.split(separator: ":").compactMap { Double($0) }
            if parts.count == 2 { return parts[0] * 60 + parts[1] }
            if parts.count == 3 { return parts[0] * 3600 + parts[1] * 60 + parts[2] }
        }
        return nil
    }

    private static func extractInt(_ any: Any?) -> Int? {
        if let i = any as? Int { return i }
        if let d = any as? Double { return Int(d.rounded()) }
        if let n = any as? NSNumber { return n.intValue }
        if let s = any as? String { return Int(s.trimmingCharacters(in: .whitespacesAndNewlines)) }
        return nil
    }
}
