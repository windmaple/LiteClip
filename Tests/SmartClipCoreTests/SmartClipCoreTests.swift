import Foundation
import XCTest
@testable import SmartClipCore

final class SmartClipCoreTests: XCTestCase {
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
            modelID: "rfdetr-nano-ane", backend: .ane, isFullyAccelerated: true, averageLatencyMs: 21.0
        )
        // Before cut stays on left speaker; at cut snaps cleanly to right speaker
        XCTAssertLessThan(track.centerX(atRelativeTime: 1.4), 0.35)
        XCTAssertGreaterThan(track.centerX(atRelativeTime: 1.5), 0.70)
    }

    func testVADChunkerRespectsMaxWindow() {
        // 65 seconds of synthetic speech-like bursts
        let sr = 16_000
        var samples = [Float](repeating: 0, count: sr * 65)
        for i in 0..<samples.count {
            let sec = Double(i) / Double(sr)
            // Brief pauses every 12 seconds
            let inPause = (sec.truncatingRemainder(dividingBy: 12.0)) > 11.2
            samples[i] = inPause ? 0.001 : 0.25 * sin(Float(sec) * 440.0 * 2 * .pi)
        }
        let windows = AudioVADChunker.chunkSpeechWindows(samples: samples, sampleRate: sr)
        XCTAssertGreaterThanOrEqual(windows.count, 3)
        XCTAssertTrue(windows.allSatisfy { ($0.end - $0.start) <= 26.5 })
    }
}
