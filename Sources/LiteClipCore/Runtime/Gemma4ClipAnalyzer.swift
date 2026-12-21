import CLiteRTLM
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

/// On-device viral clip discovery, virality scoring, hook generation, and keyword extraction
/// powered by `litert-community/gemma-4-26B-A4B-it-litert-lm` on Metal GPU with MTP speculative decoding.
public final class Gemma4ClipAnalyzer: @unchecked Sendable {
    private let lock = NSLock()
    private var engineHandle: OpaquePointer?
    private var loadedModelID: String?
    private var loadedMaxTokens: Int = 16384
    private var activeBackend: HardwareBackend = .gpu

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        lock.lock()
        let handle = engineHandle
        engineHandle = nil
        loadedModelID = nil
        lock.unlock()
        if let handle {
            litert_lm_engine_delete(handle)
        }
    }

    public func ensureLoaded(
        option: ClipLLMOption = .gemma4_26B_A4B_GPU,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (spec: LiteClipModelSpec, backend: HardwareBackend) {
        let spec = ModelRegistry.shared.spec(for: option)
        let modelURL = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
            progress?(frac * 0.75, msg)
        })

        lock.lock()
        if engineHandle != nil && loadedModelID == spec.id {
            let backend = activeBackend
            lock.unlock()
            return (spec, backend)
        }
        lock.unlock()

        let useNPU = (spec.preferredBackend == .ane && ModelRegistry.supportsAppleCoreAIANE)
        var dispatchDirPath: String? = nil
        if useNPU {
            let dir = try await LiteRTDispatchManager.shared.ensureAppleCoreAIDispatchDirectory { msg in
                progress?(0.80, msg)
            }
            dispatchDirPath = dir.path
        }

        let targetBackend: HardwareBackend = useNPU ? .ane : .gpu
        progress?(0.85, "Loading \(spec.displayName) on \(targetBackend.badgeLabel)...")

        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path
        let enableMTP = option.supportsSpeculativeDecoding
        let tokenLadder: [Int] = {
            var candidates = [option.maxTokens, 8192, 6144, 4096]
            candidates = candidates.filter { $0 <= option.maxTokens }
            var unique: [Int] = []
            for v in candidates where !unique.contains(v) { unique.append(v) }
            return unique
        }()

        let (handle, actualMaxTokens): (OpaquePointer, Int) = try await Task.detached(priority: .userInitiated) {
            var lastError: Error?
            for candidateTokens in tokenLadder {
                var settings: OpaquePointer?
                let backendStr = useNPU ? "npu" : "gpu"
                try Self.check(
                    litert_lm_engine_settings_create(modelURL.path, backendStr, nil, nil, &settings),
                    "litert_lm_engine_settings_create(\(backendStr))"
                )
                guard let settings else {
                    throw Gemma4AnalyzerError.runtimeError("Failed to allocate LiteRT-LM settings.")
                }
                defer { litert_lm_engine_settings_delete(settings) }

                if let dispatchDirPath {
                    try Self.check(
                        litert_lm_engine_settings_set_litert_dispatch_lib_dir(settings, dispatchDirPath),
                        "litert_lm_engine_settings_set_litert_dispatch_lib_dir"
                    )
                }
                try Self.check(
                    litert_lm_engine_settings_set_cache_dir(settings, cacheDir),
                    "litert_lm_engine_settings_set_cache_dir"
                )
                try Self.check(
                    litert_lm_engine_settings_set_max_num_tokens(settings, Int32(candidateTokens)),
                    "litert_lm_engine_settings_set_max_num_tokens"
                )
                // Use ringbuffers for local sliding-window attention layers (dramatically lowers KV-cache VRAM on Gemma 4 26B/31B)
                if !useNPU {
                    _ = litert_lm_engine_settings_set_use_ringbuffers_local_attention(settings, true)
                }

                // Enable MTP speculative decoding for supported models (Gemma 4 26B-A4B, Gemma 4 31B)
                if enableMTP {
                    var specConfig: OpaquePointer?
                    if litert_lm_speculative_decoding_config_create(&specConfig) == kLiteRtLmStatusOk,
                       let specConfig {
                        defer { litert_lm_speculative_decoding_config_delete(specConfig) }
                        _ = litert_lm_speculative_decoding_config_set_mode(specConfig, kLiteRtLmSpeculativeDecodingModeOn)
                        _ = litert_lm_engine_settings_set_speculative_decoding_config(settings, specConfig)
                    }
                }

                var engine: OpaquePointer?
                let status = litert_lm_engine_create(settings, &engine)
                if status == kLiteRtLmStatusOk, let engine {
                    return (engine, candidateTokens)
                }
                let detail = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "status \(status.rawValue)"
                let err = Gemma4AnalyzerError.runtimeError("litert_lm_engine_create(\(spec.id)-\(backendStr)) failed: \(detail)")
                lastError = err
                // Automatically step down context length if GPU memory budget was exceeded
                if detail.localizedCaseInsensitiveContains("resource_exhausted") || detail.localizedCaseInsensitiveContains("Not enough GPU memory") {
                    continue
                }
                throw err
            }
            throw lastError ?? Gemma4AnalyzerError.runtimeError("LiteRT-LM engine failed to initialize for \(spec.displayName).")
        }.value

        lock.lock()
        let old = engineHandle
        engineHandle = handle
        loadedModelID = spec.id
        loadedMaxTokens = actualMaxTokens
        activeBackend = targetBackend
        lock.unlock()
        if let old {
            litert_lm_engine_delete(old)
        }

        progress?(1.0, "\(spec.displayName) ready on \(targetBackend.badgeLabel)")
        return (spec, targetBackend)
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
        let (spec, backend) = try await ensureLoaded(option: config.llmModel, progress: { frac, msg in
            progress?(frac * 0.25, msg)
        })

        // Scale transcript window size to the actual allocated KV context so we never overflow context
        // when GPU memory budget stepped down maxTokens (e.g. 16384 -> 8192).
        lock.lock()
        let effectiveTokens = loadedMaxTokens
        lock.unlock()
        let budgetRatio = Double(max(4096, effectiveTokens - 2048)) / Double(max(4096, config.llmModel.maxTokens - 2048))
        let maxPromptChars = max(7_500, Int(Double(config.llmModel.maxPromptChars) * min(1.0, budgetRatio)))
        let windows = Self.partitionSegmentsIntoWindows(transcript.segments, maxChars: maxPromptChars)

        var rawCandidates: [ViralClipCandidate] = []
        let totalWindows = max(1, windows.count)

        for (wIdx, segSlice) in windows.enumerated() {
            try Task.checkCancellation()
            let frac = 0.25 + 0.70 * (Double(wIdx) / Double(totalWindows))
            progress?(
                frac,
                "\(config.llmModel.shortName) (\(backend.badgeLabel)) analyzing viral moments (section \(wIdx + 1)/\(totalWindows))..."
            )

            let clipsWanted = Self.clipsWantedPerWindow(maxClips: config.maxClips, totalWindows: totalWindows)
            let (systemPrompt, userPrompt) = Self.buildClipDiscoveryPrompt(
                segments: segSlice,
                videoDuration: transcript.duration,
                clipsWanted: clipsWanted,
                minSec: config.minClipSeconds,
                maxSec: config.maxClipSeconds,
                customFocus: config.customFocusPrompt
            )

            let rawReply = try await generate(
                systemPrompt: systemPrompt,
                userPrompt: userPrompt,
                maxOutputTokens: 2048,
                enableSpeculative: config.llmModel.supportsSpeculativeDecoding
            )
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

    // MARK: - Low-Level LiteRT-LM Generation

    public func generate(
        systemPrompt: String,
        userPrompt: String,
        maxOutputTokens: Int = 1024,
        enableSpeculative: Bool = true
    ) async throws -> String {
        try await Task.detached(priority: .userInitiated) { [self] in
            try self.generateSync(
                systemPrompt: systemPrompt,
                userPrompt: userPrompt,
                maxOutputTokens: maxOutputTokens,
                enableSpeculative: enableSpeculative
            )
        }.value
    }

    private func generateSync(
        systemPrompt: String,
        userPrompt: String,
        maxOutputTokens: Int,
        enableSpeculative: Bool
    ) throws -> String {
        lock.lock()
        defer { lock.unlock() }

        guard let engine = engineHandle else {
            throw Gemma4AnalyzerError.runtimeError("Gemma 4 engine is not loaded.")
        }

        var sessionConfig: OpaquePointer?
        try Self.check(litert_lm_session_config_create(&sessionConfig), "litert_lm_session_config_create")
        guard let sessionConfig else { throw Gemma4AnalyzerError.runtimeError("Null session config.") }
        defer { litert_lm_session_config_delete(sessionConfig) }

        var samplerParams: OpaquePointer?
        if litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, &samplerParams) == kLiteRtLmStatusOk,
           let samplerParams {
            defer { litert_lm_sampler_params_delete(samplerParams) }
            _ = litert_lm_sampler_params_set_top_k(samplerParams, 40)
            _ = litert_lm_sampler_params_set_top_p(samplerParams, 0.92)
            _ = litert_lm_sampler_params_set_temperature(samplerParams, 0.25)
            _ = litert_lm_sampler_params_set_seed(samplerParams, 42)
            _ = litert_lm_session_config_set_sampler_params(sessionConfig, samplerParams)
        }

        if enableSpeculative {
            var specConfig: OpaquePointer?
            if litert_lm_speculative_decoding_config_create(&specConfig) == kLiteRtLmStatusOk,
               let specConfig {
                defer { litert_lm_speculative_decoding_config_delete(specConfig) }
                _ = litert_lm_speculative_decoding_config_set_mode(specConfig, kLiteRtLmSpeculativeDecodingModeOn)
                _ = litert_lm_session_config_set_speculative_decoding_config(sessionConfig, specConfig)
            }
        }

        var convConfig: OpaquePointer?
        try Self.check(litert_lm_conversation_config_create(&convConfig), "litert_lm_conversation_config_create")
        guard let convConfig else { throw Gemma4AnalyzerError.runtimeError("Null conversation config.") }
        defer { litert_lm_conversation_config_delete(convConfig) }

        try Self.check(
            litert_lm_conversation_config_set_session_config(convConfig, sessionConfig),
            "litert_lm_conversation_config_set_session_config"
        )

        let systemJSON = try Self.serializeJSON([["type": "text", "text": systemPrompt]])
        try Self.check(
            litert_lm_conversation_config_set_system_message(convConfig, systemJSON),
            "litert_lm_conversation_config_set_system_message"
        )

        // Disable thinking for fastest direct JSON output from Gemma 4 26B-A4B
        let extraContextJSON = try Self.serializeJSON(["enable_thinking": false, "reasoning_effort": "off"])
        _ = litert_lm_conversation_config_set_extra_context(convConfig, extraContextJSON)

        var thinkingConfig: OpaquePointer?
        if litert_lm_thinking_config_create(&thinkingConfig) == kLiteRtLmStatusOk,
           let thinkingConfig {
            defer { litert_lm_thinking_config_delete(thinkingConfig) }
            _ = litert_lm_thinking_config_set_enable_thinking(thinkingConfig, false)
            _ = litert_lm_thinking_config_set_thinking_token_budget(thinkingConfig, 0)
            _ = litert_lm_conversation_config_set_thinking_config(convConfig, thinkingConfig)
        }

        var conversation: OpaquePointer?
        try Self.check(
            litert_lm_conversation_create(engine, convConfig, &conversation),
            "litert_lm_conversation_create"
        )
        guard let conversation else { throw Gemma4AnalyzerError.runtimeError("Null conversation.") }
        defer { litert_lm_conversation_delete(conversation) }

        var optionalArgs: OpaquePointer?
        try Self.check(
            litert_lm_conversation_optional_args_create(&optionalArgs),
            "litert_lm_conversation_optional_args_create"
        )
        guard let optionalArgs else { throw Gemma4AnalyzerError.runtimeError("Null optional args.") }
        defer { litert_lm_conversation_optional_args_delete(optionalArgs) }
        _ = litert_lm_conversation_optional_args_set_max_output_tokens(optionalArgs, Int32(maxOutputTokens))

        if litert_lm_thinking_config_create(&thinkingConfig) == kLiteRtLmStatusOk,
           let thinkingConfig {
            defer { litert_lm_thinking_config_delete(thinkingConfig) }
            _ = litert_lm_thinking_config_set_enable_thinking(thinkingConfig, false)
            _ = litert_lm_thinking_config_set_thinking_token_budget(thinkingConfig, 0)
            _ = litert_lm_conversation_optional_args_set_thinking_config(optionalArgs, thinkingConfig)
        }

        let userJSON = try Self.serializeJSON([
            "role": "user",
            "content": [["type": "text", "text": userPrompt]]
        ])

        var responsePtr: OpaquePointer?
        try Self.check(
            litert_lm_conversation_send_message(conversation, userJSON, extraContextJSON, optionalArgs, &responsePtr),
            "litert_lm_conversation_send_message"
        )
        guard let responsePtr else { throw Gemma4AnalyzerError.runtimeError("Null response.") }
        defer { litert_lm_json_response_delete(responsePtr) }

        var responseCStr: UnsafePointer<CChar>?
        try Self.check(
            litert_lm_json_response_get_string(responsePtr, &responseCStr),
            "litert_lm_json_response_get_string"
        )
        guard let responseCStr else { throw Gemma4AnalyzerError.runtimeError("Null response text.") }

        return Self.extractAssistantText(fromResponseJSON: String(cString: responseCStr))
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
        let end = snapEnd(targetEnd, in: segments)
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

    private static func snapEnd(_ t: TimeInterval, in segments: [TranscriptSegment]) -> TimeInterval {
        snapEndToCompleteSentence(t, minEnd: 0, maxEnd: nil, in: segments)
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

    private static func serializeJSON(_ object: Any) throws -> String {
        let data = try JSONSerialization.data(withJSONObject: object)
        guard let str = String(data: data, encoding: .utf8) else {
            throw Gemma4AnalyzerError.runtimeError("Failed to serialize JSON.")
        }
        return str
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

    private static func check(_ status: LiteRtLmStatusCode, _ op: String) throws {
        guard status == kLiteRtLmStatusOk else {
            let detail = litert_lm_get_last_error_message().map { String(cString: $0) } ?? "status \(status.rawValue)"
            throw Gemma4AnalyzerError.runtimeError("\(op) failed: \(detail)")
        }
    }
}
