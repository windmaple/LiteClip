import Foundation
import XCTest
@testable import LiteClipCore

final class LiteClipCoreTests: XCTestCase {
    func testWordTimingSynthesisAndChunking() {
        let words = SRTFormatter.synthesizeWordTimings(
            text: "This single trick changes everything for creators!",
            startTime: 10.0,
            endTime: 13.5
        )
        XCTAssertEqual(words.count, 7)
        XCTAssertEqual(words.first?.startTime ?? -1, 10.0, accuracy: 0.01)
        XCTAssertEqual(words.last?.endTime ?? -1, 13.5, accuracy: 0.01)

        let seg = TranscriptSegment(id: 1, startTime: 10.0, endTime: 13.5, text: "This single trick changes everything for creators!", words: words)
        let chunks = DynamicSubtitleRenderer.buildChunks(from: [seg], style: .viralPop)
        XCTAssertGreaterThanOrEqual(chunks.count, 2)
        XCTAssertTrue(chunks.allSatisfy { $0.words.count <= SubtitleStyle.viralPop.maxWordsPerChunk })
    }

    func testGemmaClipJSONParsingAndDeduplication() {
        let segments = [
            TranscriptSegment(id: 1, startTime: 0.0, endTime: 10.0, text: "Welcome everyone to the show."),
            TranscriptSegment(id: 2, startTime: 10.0, endTime: 28.0, text: "Here is the biggest mistake founders make in AI."),
            TranscriptSegment(id: 3, startTime: 28.0, endTime: 45.0, text: "Instead, ship fast and measure on real devices."),
            TranscriptSegment(id: 4, startTime: 60.0, endTime: 85.0, text: "Now let's talk about Apple Neural Engine speed.")
        ]
        let rawGemmaOutput = """
        <thought|>Let me pick the best moments.<channel|>
        ```json
        [
          {
            "start": 10.2,
            "end": 44.8,
            "title": "The Biggest Mistake AI Founders Make",
            "hook": "Here is the biggest mistake founders make in AI.",
            "reason": "Strong contrarian hook with actionable payoff.",
            "score": 94,
            "hook_score": 96,
            "flow_score": 92,
            "engagement_score": 95,
            "shareability_score": 91,
            "keywords": ["mistake", "founders", "devices"]
          },
          {
            "start": 11.0,
            "end": 44.0,
            "title": "Duplicate Overlapping Clip",
            "hook": "Overlap",
            "reason": "Should be deduplicated.",
            "score": 80
          },
          {
            "start": 60.0,
            "end": 85.0,
            "title": "Why Apple Neural Engine Changes Everything",
            "hook": "Apple Neural Engine speed.",
            "reason": "High curiosity tech insight.",
            "score": 88,
            "keywords": ["Neural", "speed"]
          }
        ]
        ```
        """
        let parsed = Gemma4ClipAnalyzer.parseClipCandidatesJSON(
            rawGemmaOutput,
            allSegments: segments,
            videoDuration: 90.0,
            minSec: 15.0,
            maxSec: 60.0
        )
        XCTAssertEqual(parsed.count, 3)
        let deduped = Gemma4ClipAnalyzer.deduplicateAndRank(parsed, maxClips: 3)
        XCTAssertEqual(deduped.count, 2)
        XCTAssertEqual(deduped[0].score, 94)
        XCTAssertEqual(deduped[0].startTime, 10.0, accuracy: 0.01)
        XCTAssertEqual(deduped[0].endTime, 45.0, accuracy: 0.01)
        XCTAssertEqual(deduped[1].score, 88)

        // Verify wrapped {"clips": [...]} JSON handling
        let wrappedOutput = """
        {"clips":[{"start":10.0,"end":45.0,"title":"Wrapped Clip","hook":"Hook","reason":"Reason","score":91,"keywords":["AI"]}]}
        """
        let parsedWrapped = Gemma4ClipAnalyzer.parseClipCandidatesJSON(
            wrappedOutput,
            allSegments: segments,
            videoDuration: 90.0,
            minSec: 15.0,
            maxSec: 60.0
        )
        XCTAssertEqual(parsedWrapped.count, 1)
        XCTAssertEqual(parsedWrapped[0].title, "Wrapped Clip")

        // Verify truncated JSON array salvage
        let truncatedOutput = """
        [{"start":10.0,"end":45.0,"title":"Complete Clip","hook":"Hook","reason":"Reason","score":90},{"start":60.0,"end":85.0,"title":"Cut Off
        """
        let parsedTruncated = Gemma4ClipAnalyzer.parseClipCandidatesJSON(
            truncatedOutput,
            allSegments: segments,
            videoDuration: 90.0,
            minSec: 15.0,
            maxSec: 60.0
        )
        XCTAssertEqual(parsedTruncated.count, 1)
        XCTAssertEqual(parsedTruncated[0].title, "Complete Clip")
    }

    func testCropTrajectoryCutPreservationAndSmoothing() {
        let samples: [(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool)] = [
            (0.0, 0.25, 0.9, false),
            (0.5, 0.26, 0.9, false),
            (1.0, 0.25, 0.9, false),
            (1.5, 0.78, 0.95, true), // shot cut to speaker on right
            (2.0, 0.77, 0.95, false),
            (2.5, 0.79, 0.95, false)
        ]
        let smoothed = RFDETRReframer.smoothTrajectory(samples)
        XCTAssertEqual(smoothed.count, 6)
        XCTAssertTrue(smoothed[3].isCut)
        XCTAssertLessThan(smoothed[2].centerX, 0.35)
        XCTAssertGreaterThan(smoothed[3].centerX, 0.70)

        let track = CropTrack(
            clipStart: 0, clipEnd: 2.5, keyframes: smoothed,
            modelID: "rfdetr-nano-ane", backend: .ane, isFullyAccelerated: true, averageLatencyMs: 15.0
        )
        XCTAssertLessThan(track.centerX(atRelativeTime: 1.4), 0.35)
        XCTAssertGreaterThan(track.centerX(atRelativeTime: 1.5), 0.70)

        // Sudden subject switch without explicit cut flag should also snap with zero lag
        let switchSamples: [(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool)] = [
            (0.0, 0.25, 0.9, false),
            (0.25, 0.26, 0.9, false),
            (0.50, 0.76, 0.92, false),
            (0.75, 0.77, 0.92, false)
        ]
        let switchSmoothed = RFDETRReframer.smoothTrajectory(switchSamples)
        XCTAssertTrue(switchSmoothed[2].isCut)
        XCTAssertGreaterThan(switchSmoothed[2].centerX, 0.72)
    }

    func testVADChunkerRespectsMaxWindow() {
        let sr = 16_000
        var samples = [Float](repeating: 0, count: sr * 65)
        for i in 0..<samples.count {
            let sec = Double(i) / Double(sr)
            let inPause = (sec.truncatingRemainder(dividingBy: 12.0)) > 11.2
            samples[i] = inPause ? 0.001 : 0.25 * sin(Float(sec) * 440.0 * 2 * .pi)
        }
        let windows = AudioVADChunker.chunkSpeechWindows(samples: samples, sampleRate: sr)
        XCTAssertGreaterThanOrEqual(windows.count, 4)
        XCTAssertTrue(windows.allSatisfy { ($0.end - $0.start) <= 18.5 })
    }

    func testAcousticClipBoundRefinementExtendsMidSentenceAndTrimsBleed() {
        let sr = 16_000
        // Build 10s of synthetic speech:
        // [0.5s .. 4.8s] Sentence 1
        // [4.8s .. 5.4s] 600ms natural pause
        // [5.4s .. 9.0s] Sentence 2
        var samples = [Float](repeating: 0, count: sr * 10)
        for i in 0..<samples.count {
            let t = Double(i) / Double(sr)
            let speaking = (t >= 0.5 && t <= 4.8) || (t >= 5.4 && t <= 9.0)
            samples[i] = speaking ? 0.25 * sin(Float(t) * 320.0 * 2 * .pi) : 0.0005
        }

        // Case 1: clipEnd lands mid-sentence at 4.2s -> should extend past 4.8s into the pause (~4.96s)
        let (_, extendedEnd) = AudioVADChunker.refineClipBounds(
            samples: samples,
            sampleRate: sr,
            windowOrigin: 0.0,
            clipStart: 0.5,
            clipEnd: 4.2,
            videoDuration: 10.0
        )
        XCTAssertGreaterThanOrEqual(extendedEnd, 4.85)
        XCTAssertLessThanOrEqual(extendedEnd, 5.35)

        // Case 2: clipEnd bled into first 0.35s of Sentence 2 (at 5.75s) -> should pull back into pause (~4.94s..5.35s)
        let (_, trimmedEnd) = AudioVADChunker.refineClipBounds(
            samples: samples,
            sampleRate: sr,
            windowOrigin: 0.0,
            clipStart: 0.5,
            clipEnd: 5.75,
            videoDuration: 10.0
        )
        XCTAssertGreaterThanOrEqual(trimmedEnd, 4.85)
        XCTAssertLessThanOrEqual(trimmedEnd, 5.40)

        // Verify cross-window seam stitching repairs dangling words & reflexive continuations
        let broken = [
            TranscriptSegment(id: 1, startTime: 0.0, endTime: 5.0, text: "You can deeply improve model development."),
            TranscriptSegment(id: 2, startTime: 5.1, endTime: 6.5, text: "Itself, right?"),
            TranscriptSegment(id: 3, startTime: 7.2, endTime: 10.0, text: "It's interesting to think about how the."),
            TranscriptSegment(id: 4, startTime: 10.1, endTime: 14.0, text: "Private frontier labs handle safety.")
        ]
        let stitched = Qwen3ASREngine.stitchBrokenWindowSeams(broken)
        XCTAssertEqual(stitched.count, 2)
        XCTAssertTrue(stitched[0].text.contains("model development itself, right?"))
        XCTAssertTrue(stitched[1].text.contains("how the private frontier labs"))
    }

    func testModelStackAndClipLengthPresets() {
        XCTAssertEqual(ClipLLMOption.allCases, [.gemma4_31B_GPU])
        XCTAssertEqual(ClipLLMOption.parseCLI("gemma4"), .gemma4_31B_GPU)
        XCTAssertEqual(ClipLLMOption.parseCLI("31b"), .gemma4_31B_GPU)
        XCTAssertEqual(ClipLLMOption.parseCLI("gemma4-31b"), .gemma4_31B_GPU)
        XCTAssertNil(ClipLLMOption.parseCLI("gemma4-26b"))
        XCTAssertNil(ClipLLMOption.parseCLI("qwen4"))

        XCTAssertEqual(LiteClipModelSpec.spec(withID: "gemma4-31b-gpu")?.repoID, "litert-community/gemma-4-31B-it-litert-lm")
        XCTAssertEqual(LiteClipModelSpec.spec(withID: "gemma4-31b-gpu")?.fileName, "gemma-4-31B-it-gpu.litertlm")
        XCTAssertNil(LiteClipModelSpec.spec(withID: "gemma4-26b-a4b-gpu"))
        XCTAssertEqual(LiteClipModelSpec.spec(withID: "qwen3-asr-0.6b")?.repoID, "litert-community/Qwen3-ASR-0.6B")
        XCTAssertEqual(LiteClipModelSpec.spec(withID: "qwen3-asr-0.6b")?.fileName, "qwen3_asr_0.6b_5s_i8.litertlm")
        XCTAssertEqual(LiteClipModelSpec.spec(withID: "qwen3-asr-0.6b")?.preferredBackend, .gpu)
        XCTAssertFalse(LiteClipModelSpec.qwen3ASR06B.isDirectoryBundle)

        // Verify 5-second overlapping ASR window seam merging (including chopped edge words & CJK)
        let mergedChopped = Qwen3ASREngine.mergeOverlappingTranscripts(
            "Hey everyone, welcome back to the studio. Today we are talking about something why.",
            "Talking about something wild that happened yesterday."
        )
        XCTAssertEqual(
            mergedChopped,
            "Hey everyone, welcome back to the studio. Today we are talking about something wild that happened yesterday."
        )
        let mergedExact = Qwen3ASREngine.mergeOverlappingTranscripts(
            "Artificial intelligence is moving fast right now",
            "fast right now and changing software engineering."
        )
        XCTAssertEqual(
            mergedExact,
            "Artificial intelligence is moving fast right now and changing software engineering."
        )
        let mergedDash = Qwen3ASREngine.mergeOverlappingTranscripts(
            "without paying a single cent in API fees that is.",
            "And API fees—that is the future of local creative tools."
        )
        XCTAssertEqual(
            mergedDash,
            "without paying a single cent in API fees - that is the future of local creative tools."
        )
        let mergedCJK = Qwen3ASREngine.mergeOverlappingTranscripts(
            "今天我们来聊聊人工智能的发展趋",
            "人工智能的发展趋势和未来"
        )
        XCTAssertEqual(mergedCJK, "今天我们来聊聊人工智能的发展趋势和未来")

        // Verify multi-window clip requests always produce enough candidates for maxClips (e.g. 5 across 2 windows)
        XCTAssertEqual(Gemma4ClipAnalyzer.clipsWantedPerWindow(maxClips: 5, totalWindows: 1), 5)
        XCTAssertGreaterThanOrEqual(Gemma4ClipAnalyzer.clipsWantedPerWindow(maxClips: 5, totalWindows: 2) * 2, 5)
        XCTAssertEqual(Gemma4ClipAnalyzer.clipsWantedPerWindow(maxClips: 5, totalWindows: 2), 4)
        XCTAssertEqual(Gemma4ClipAnalyzer.clipsWantedPerWindow(maxClips: 4, totalWindows: 2), 3)

        var cfg = PipelineConfig()
        XCTAssertEqual(cfg.llmModel, .gemma4_31B_GPU)
        XCTAssertEqual(cfg.lengthPreset, .auto)
        XCTAssertEqual(cfg.minClipSeconds, 15)
        XCTAssertEqual(cfg.maxClipSeconds, 60)
        cfg.lengthPreset = .medium30s
        XCTAssertEqual(cfg.minClipSeconds, 20)
        XCTAssertEqual(cfg.maxClipSeconds, 40)
        XCTAssertEqual(ClipLengthPreset.parseCLI("15s"), .short15s)
        XCTAssertEqual(ClipLengthPreset.parseCLI("auto"), .auto)
    }

    func testModelRemovalDeletesOwnedWeightsAndCompiledCache() throws {
        let testSpec = LiteClipModelSpec(
            id: "unit-test-dummy-model-\(UUID().uuidString)",
            displayName: "Dummy Test Model",
            role: .llm,
            repoID: "litert-community/unit-test-dummy-\(UUID().uuidString)",
            fileName: "dummy.litertlm",
            preferredBackend: .gpu,
            estimatedBytes: 1_500_000,
            minimumMacOSMajor: 15,
            notes: "Temporary test model"
        )
        let registry = ModelRegistry.shared
        let modelURL = registry.ownedModelFileURL(for: testSpec)
        try FileManager.default.createDirectory(at: modelURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data(repeating: 0xAB, count: 1_500_000).write(to: modelURL)

        let compiledCacheDir = registry.cacheDir(for: testSpec.id)
        let cacheArtifact = compiledCacheDir.appendingPathComponent("compiled.bin")
        try Data(repeating: 0xCD, count: 200_000).write(to: cacheArtifact)

        if case .liteClipOwned(let url, let mBytes, let cBytes) = registry.cacheLocation(for: testSpec) {
            XCTAssertEqual(url.path, modelURL.path)
            XCTAssertEqual(mBytes, 1_500_000)
            XCTAssertEqual(cBytes, 200_000)
        } else {
            XCTFail("Expected liteClipOwned cache location")
        }

        let freed = try registry.removeModel(testSpec)
        XCTAssertGreaterThanOrEqual(freed, 1_700_000)
        XCTAssertEqual(registry.cacheLocation(for: testSpec), .notDownloaded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: modelURL.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: compiledCacheDir.path))
    }
}
