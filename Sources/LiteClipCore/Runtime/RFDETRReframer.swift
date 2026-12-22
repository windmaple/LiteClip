import AVFoundation
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import MediaPipeTasksVision

public enum RFDETRReframerError: LocalizedError {
    case runtimeError(String)

    public var errorDescription: String? {
        switch self {
        case .runtimeError(let msg): return "RF-DETR MediaPipe Vision error: \(msg)"
        }
    }
}

/// On-device active speaker / person tracking for 9:16 Auto-Reframing powered by
/// `litert-community/MediaPipe-ObjectDetector-RFDETR-Nano` via `MediaPipeTasksVision`
/// (`ObjectDetector`), prioritizing Apple Neural Engine (ANE / `.npu`) with automatic Metal GPU fallback.
public final class RFDETRReframer: @unchecked Sendable {
    private let lock = NSLock()
    private var detector: ObjectDetector?
    private var activeSpec: LiteClipModelSpec?
    private var activeBackend: HardwareBackend = .ane
    private var isFullyAccelerated: Bool = false
    public var debugSignatureSummary: String = ""

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        lock.withLock {
            detector = nil
            activeSpec = nil
            isFullyAccelerated = false
        }
    }

    /// Loads RF-DETR Nano via MediaPipe `ObjectDetector`, prioritizing Apple Neural Engine (ANE)
    /// and falling back to Metal GPU if NPU is unavailable.
    public func ensureLoaded(
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (spec: LiteClipModelSpec, backend: HardwareBackend, fullyAccelerated: Bool) {
        if let cached = lock.withLock({ () -> (LiteClipModelSpec, HardwareBackend, Bool)? in
            guard detector != nil, let spec = activeSpec else { return nil }
            return (spec, activeBackend, isFullyAccelerated)
        }) {
            return cached
        }

        if Delegate.isNPUAvailable || ModelRegistry.supportsAppleCoreAIANE {
            do {
                let spec = LiteClipModelSpec.rfdetrNanoANE
                let modelURL = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
                    progress?(frac * 0.65, msg)
                })
                progress?(0.8, "Loading RF-DETR Nano via MediaPipe Vision (ANE)...")
                try await Task.detached(priority: .userInitiated) { [self] in
                    try self.loadDetectorSync(
                        modelPath: modelURL.path,
                        spec: spec,
                        delegate: .npu,
                        backend: .ane
                    )
                }.value
                progress?(1.0, "RF-DETR Nano ready on ANE")
                return (spec, .ane, true)
            } catch {
                unload()
                progress?(0.5, "ANE unavailable (\(error.localizedDescription)); falling back to Metal GPU...")
            }
        }

        let gpuSpec = LiteClipModelSpec.rfdetrNanoGPU
        let gpuModelURL = try await ModelRegistry.shared.ensureModel(gpuSpec, progress: { frac, msg in
            progress?(0.5 + frac * 0.35, msg)
        })
        progress?(0.9, "Loading RF-DETR Nano via MediaPipe Vision (Metal GPU)...")
        try await Task.detached(priority: .userInitiated) { [self] in
            try self.loadDetectorSync(
                modelPath: gpuModelURL.path,
                spec: gpuSpec,
                delegate: .gpu,
                backend: .gpu
            )
        }.value
        progress?(1.0, "RF-DETR Nano ready on Metal GPU")
        return (gpuSpec, .gpu, true)
    }

    private func loadDetectorSync(
        modelPath: String,
        spec: LiteClipModelSpec,
        delegate: Delegate,
        backend: HardwareBackend
    ) throws {
        let options = ObjectDetectorOptions(
            baseOptions: BaseOptions(modelAssetPath: modelPath, delegate: delegate),
            runningMode: .image,
            maxResults: 20,
            scoreThreshold: 0.25
        )
        let created = try ObjectDetector(options: options)
        lock.withLock {
            self.detector = created
            self.activeSpec = spec
            self.activeBackend = backend
            self.isFullyAccelerated = (backend != .cpu)
            self.debugSignatureSummary = "MediaPipeTasksVision.ObjectDetector (\(spec.fileName), delegate=\(backend.badgeLabel))"
        }
    }

    public struct DetectedObject: Sendable {
        public let category: Int
        public let categoryName: String?
        public let box: PersonDetection

        public var isPerson: Bool {
            if let name = categoryName?.lowercased(), !name.isEmpty {
                return name == "person"
            }
            return category == 1 || category == 0
        }
    }

    /// Runs RF-DETR Nano via MediaPipe `ObjectDetector` on a single frame and returns all COCO detections.
    public func detectObjects(in image: CGImage, scoreThreshold: Float = 0.30) throws -> (detections: [DetectedObject], latencyMs: Double) {
        lock.lock()
        defer { lock.unlock() }

        guard let detector else {
            throw RFDETRReframerError.runtimeError("RF-DETR ObjectDetector is not loaded.")
        }

        let imgW = Double(max(1, image.width))
        let imgH = Double(max(1, image.height))
        let mpImage = try MPImage(cgImage: image)

        let t0 = CFAbsoluteTimeGetCurrent()
        let result = try detector.detect(image: mpImage)
        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        var objects: [DetectedObject] = []
        objects.reserveCapacity(result.detections.count)
        for det in result.detections {
            guard let top = det.categories.first, top.score >= scoreThreshold else { continue }
            let rect = det.boundingBox
            let xmin = max(0.0, min(1.0, Double(rect.minX) / imgW))
            let ymin = max(0.0, min(1.0, Double(rect.minY) / imgH))
            let xmax = max(0.0, min(1.0, Double(rect.maxX) / imgW))
            let ymax = max(0.0, min(1.0, Double(rect.maxY) / imgH))
            guard xmax > xmin + 0.01 && ymax > ymin + 0.01 else { continue }

            objects.append(
                DetectedObject(
                    category: top.index,
                    categoryName: top.categoryName,
                    box: PersonDetection(minX: xmin, minY: ymin, maxX: xmax, maxY: ymax, score: top.score)
                )
            )
        }
        objects.sort { $0.box.score > $1.box.score }
        return (objects, latencyMs)
    }

    /// Computes a zero-lag, exact-frame shot-cut-aware 9:16 horizontal crop trajectory across `[start, end]`.
    /// Scans every video frame via `AVAssetReader` for single-frame shot-cut precision, runs RF-DETR Nano (ANE)
    /// on every cut frame and at `sampleFPS`, and applies zero-phase centered stabilization (no causal lag).
    public func trackClip(
        videoURL: URL,
        start: TimeInterval,
        end: TimeInterval,
        sampleFPS: Double = 4.0,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> CropTrack {
        let (spec, backend, fullyAccel) = try await ensureLoaded(progress: { frac, msg in
            progress?(frac * 0.25, msg)
        })

        progress?(0.28, "Scanning frames & shot cuts for AI auto-reframe...")
        let clipStart = max(0, start)
        let clipDuration = max(0.2, end - clipStart)

        if let fastTrack = try? await trackClipWithAssetReader(
            videoURL: videoURL,
            clipStart: clipStart,
            clipDuration: clipDuration,
            sampleFPS: sampleFPS,
            spec: spec,
            backend: backend,
            fullyAccel: fullyAccel,
            progress: progress
        ) {
            return fastTrack
        }

        // Fallback path using exact-timestamp AVAssetImageGenerator
        let frames = try await VideoInspector.sampleFrames(
            from: videoURL,
            start: start,
            end: end,
            fps: sampleFPS,
            maxDimension: 480
        )

        guard !frames.isEmpty else {
            return CropTrack(
                clipStart: start,
                clipEnd: end,
                keyframes: [CropKeyframe(time: 0, centerX: 0.5, confidence: 0)],
                modelID: spec.id,
                backend: backend,
                isFullyAccelerated: fullyAccel,
                averageLatencyMs: 0
            )
        }

        var rawSamples: [(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool)] = []
        rawSamples.reserveCapacity(frames.count)
        var prevFingerprint: [Float]?
        var recentDiffs: [Float] = []
        var prevTrackedX: Double = 0.5
        var totalLatencyMs: Double = 0

        for (idx, frame) in frames.enumerated() {
            try Task.checkCancellation()
            let frac = 0.30 + 0.65 * (Double(idx) / Double(frames.count))
            progress?(frac, "Tracking active speaker on \(backend.badgeLabel) (\(idx + 1)/\(frames.count))...")

            let fp = Self.computeFrameFingerprint(frame.image)
            let isCut: Bool
            if let prev = prevFingerprint {
                let diff = Self.fingerprintDifference(prev, fp)
                let med = Self.medianFloat(recentDiffs) ?? 0.03
                isCut = diff > 0.16 || (diff > 0.09 && diff > med * 3.5)
                if !isCut {
                    recentDiffs.append(diff)
                    if recentDiffs.count > 8 { recentDiffs.removeFirst() }
                }
            } else {
                isCut = false
            }
            prevFingerprint = fp

            let (allObjects, latencyMs) = try await Task.detached(priority: .userInitiated) { [self] in
                try self.detectObjects(in: frame.image, scoreThreshold: 0.35)
            }.value
            totalLatencyMs += latencyMs

            let people: [PersonDetection] = allObjects.filter { $0.isPerson }.map { $0.box }
            let subjectCandidates: [PersonDetection] = !people.isEmpty
                ? people
                : allObjects.filter { $0.box.score >= 0.50 }.map { $0.box }

            if let primary = Self.choosePrimarySubject(from: subjectCandidates, previousCenterX: isCut ? 0.5 : prevTrackedX, isCut: isCut) {
                prevTrackedX = primary.centerX
                rawSamples.append((frame.relativeTime, primary.centerX, primary.score, isCut))
            } else {
                let fallbackX = isCut ? 0.5 : prevTrackedX
                prevTrackedX = fallbackX
                rawSamples.append((frame.relativeTime, fallbackX, 0.0, isCut))
            }
        }

        let smoothed = Self.smoothTrajectory(rawSamples)
        let avgLatency = totalLatencyMs / Double(max(1, frames.count))
        progress?(1.0, String(format: "Tracked %d frames on %@ (%.1f ms/frame)", frames.count, backend.badgeLabel, avgLatency))

        return CropTrack(
            clipStart: start,
            clipEnd: end,
            keyframes: smoothed,
            modelID: spec.id,
            backend: backend,
            isFullyAccelerated: fullyAccel,
            averageLatencyMs: avgLatency
        )
    }

    /// Hardware-decoded sequential frame scan via `AVAssetReader`.
    /// Checks EVERY video frame for instant single-frame shot cuts and runs RF-DETR Nano (ANE)
    /// on every cut frame plus regular `sampleFPS` intervals with exact PTS alignment to `ShortVideoExporter`.
    private func trackClipWithAssetReader(
        videoURL: URL,
        clipStart: TimeInterval,
        clipDuration: TimeInterval,
        sampleFPS: Double,
        spec: LiteClipModelSpec,
        backend: HardwareBackend,
        fullyAccel: Bool,
        progress: (@Sendable (Double, String) -> Void)?
    ) async throws -> CropTrack {
        let asset = AVURLAsset(url: videoURL)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = tracks.first else {
            throw RFDETRReframerError.runtimeError("No video track available for tracking.")
        }
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let ciOrientation = Self.coreImageOrientationTransform(for: preferredTransform)

        let timeRange = CMTimeRange(
            start: CMTime(seconds: clipStart, preferredTimescale: 600),
            duration: CMTime(seconds: clipDuration, preferredTimescale: 600)
        )
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = timeRange
        let output = AVAssetReaderTrackOutput(
            track: videoTrack,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw RFDETRReframerError.runtimeError("Cannot attach tracking video reader output.")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw RFDETRReframerError.runtimeError(reader.error?.localizedDescription ?? "Tracking reader failed.")
        }

        let sampleInterval = 1.0 / max(1.0, sampleFPS)
        let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])

        var rawSamples: [(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool)] = []
        var prevFingerprint: [Float]?
        var recentDiffs: [Float] = []
        var prevFrameTime: TimeInterval = 0
        var lastDetectTime: TimeInterval = -999
        var lastCutTime: TimeInterval = -999
        var prevTrackedX: Double = 0.5
        var prevTrackedConf: Float = 0.0
        var totalLatencyMs: Double = 0
        var detectCount = 0
        var lastProgressUpdate = CFAbsoluteTimeGetCurrent()

        while let sampleBuffer = output.copyNextSampleBuffer() {
            try Task.checkCancellation()
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { continue }
            let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
            let relTime = max(0, CMTimeGetSeconds(CMTimeSubtract(pts, timeRange.start)))

            let fp = Self.computePixelBufferFingerprint(pixelBuffer)
            var isCut = false
            if let prev = prevFingerprint {
                let diff = Self.fingerprintDifference(prev, fp)
                let med = Self.medianFloat(recentDiffs) ?? 0.015
                // Adjacent 24/30fps frames in the same shot differ by ~0.005-0.025;
                // a studio camera cut spikes to >= 0.075 AND >= 4.2x the rolling median (or >= 0.14 absolute).
                if (relTime - lastCutTime) >= 0.25 && (diff >= 0.14 || (diff >= 0.072 && diff >= med * 4.2)) {
                    isCut = true
                    lastCutTime = relTime
                    recentDiffs.removeAll(keepingCapacity: true)
                } else {
                    recentDiffs.append(diff)
                    if recentDiffs.count > 10 { recentDiffs.removeFirst() }
                }
            }
            prevFingerprint = fp

            let shouldDetect = rawSamples.isEmpty || isCut || (relTime - lastDetectTime >= sampleInterval)
            if shouldDetect {
                // Anchor the outgoing shot right before the cut frame so interpolation never drifts before the cut
                if isCut, let last = rawSamples.last, prevFrameTime > last.time + 0.005 {
                    rawSamples.append((prevFrameTime, last.centerX, last.confidence, false))
                }

                let cgImage = autoreleasepool { () -> CGImage? in
                    var ci = CIImage(cvPixelBuffer: pixelBuffer)
                    if !ciOrientation.isIdentity {
                        ci = ci.transformed(by: ciOrientation)
                    }
                    let ext = ci.extent
                    if ext.origin != .zero {
                        ci = ci.transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
                    }
                    return ciContext.createCGImage(ci, from: ci.extent)
                }

                if let cgImage {
                    let (allObjects, latencyMs) = try await Task.detached(priority: .userInitiated) { [self] in
                        try self.detectObjects(in: cgImage, scoreThreshold: 0.35)
                    }.value
                    totalLatencyMs += latencyMs
                    detectCount += 1
                    lastDetectTime = relTime

                    let people: [PersonDetection] = allObjects.filter { $0.isPerson }.map { $0.box }
                    let subjectCandidates: [PersonDetection] = !people.isEmpty
                        ? people
                        : allObjects.filter { $0.box.score >= 0.50 }.map { $0.box }

                    if let primary = Self.choosePrimarySubject(from: subjectCandidates, previousCenterX: isCut ? 0.5 : prevTrackedX, isCut: isCut) {
                        prevTrackedX = primary.centerX
                        prevTrackedConf = primary.score
                        rawSamples.append((relTime, primary.centerX, primary.score, isCut))
                    } else {
                        let fallbackX = isCut ? 0.5 : prevTrackedX
                        prevTrackedX = fallbackX
                        prevTrackedConf = 0.0
                        rawSamples.append((relTime, fallbackX, 0.0, isCut))
                    }

                    let now = CFAbsoluteTimeGetCurrent()
                    if now - lastProgressUpdate >= 0.12 {
                        lastProgressUpdate = now
                        let frac = 0.30 + 0.65 * min(1.0, relTime / max(0.1, clipDuration))
                        progress?(frac, "Tracking active speaker on \(backend.badgeLabel) (\(detectCount) samples)...")
                    }
                }
            }

            prevFrameTime = relTime
        }

        guard !rawSamples.isEmpty else {
            return CropTrack(
                clipStart: clipStart,
                clipEnd: clipStart + clipDuration,
                keyframes: [CropKeyframe(time: 0, centerX: 0.5, confidence: 0)],
                modelID: spec.id,
                backend: backend,
                isFullyAccelerated: fullyAccel,
                averageLatencyMs: 0
            )
        }

        // Ensure trajectory spans through the final video frame
        if let last = rawSamples.last, prevFrameTime > last.time + 0.02 {
            rawSamples.append((prevFrameTime, prevTrackedX, prevTrackedConf, false))
        }

        let smoothed = Self.smoothTrajectory(rawSamples)
        let avgLatency = totalLatencyMs / Double(max(1, detectCount))
        progress?(1.0, String(format: "Tracked %d samples on %@ (%.1f ms/frame)", detectCount, backend.badgeLabel, avgLatency))

        return CropTrack(
            clipStart: clipStart,
            clipEnd: clipStart + clipDuration,
            keyframes: smoothed,
            modelID: spec.id,
            backend: backend,
            isFullyAccelerated: fullyAccel,
            averageLatencyMs: avgLatency
        )
    }

    // MARK: - Trajectory Planning (Primary Subject + Zero-Lag Shot Cuts & Centered Smoothing)

    public static func choosePrimarySubject(
        from people: [PersonDetection],
        previousCenterX: Double,
        isCut: Bool
    ) -> PersonDetection? {
        guard !people.isEmpty else { return nil }
        if people.count == 1 { return people[0] }

        // Favor prominent foreground speakers (large area + high confidence) with continuity bonus
        return people.max { a, b in
            let scoreA = subjectPriority(a, previousCenterX: previousCenterX, isCut: isCut)
            let scoreB = subjectPriority(b, previousCenterX: previousCenterX, isCut: isCut)
            return scoreA < scoreB
        }
    }

    private static func subjectPriority(_ p: PersonDetection, previousCenterX: Double, isCut: Bool) -> Double {
        let sizeScore = sqrt(max(0.001, p.area)) * 1.4
        let confScore = Double(p.score) * 0.5
        let continuityPenalty = isCut ? 0.0 : abs(p.centerX - previousCenterX) * 0.35
        let centerBias = abs(p.centerX - 0.5) * 0.08
        return sizeScore + confScore - continuityPenalty - centerBias
    }

    /// Applies zero-phase (non-lagging) stabilization + intra-shot centered smoothing while preserving
    /// instant single-frame camera cuts. Also splits on large sudden subject switches (`>= 0.24`).
    public static func smoothTrajectory(
        _ samples: [(time: TimeInterval, centerX: Double, confidence: Float, isCut: Bool)]
    ) -> [CropKeyframe] {
        guard !samples.isEmpty else { return [] }

        // Partition into continuous shots separated by `isCut` OR a large sudden subject switch
        var shotRanges: [Range<Int>] = []
        var shotStart = 0
        for i in 1..<samples.count {
            let suddenSwitch = abs(samples[i].centerX - samples[i - 1].centerX) >= 0.24
                && samples[i].confidence >= 0.45
                && samples[i - 1].confidence >= 0.45
            if samples[i].isCut || suddenSwitch {
                shotRanges.append(shotStart..<i)
                shotStart = i
            }
        }
        shotRanges.append(shotStart..<samples.count)

        var output: [CropKeyframe] = []
        output.reserveCapacity(samples.count)

        for (shotIdx, range) in shotRanges.enumerated() {
            let shot = Array(samples[range])
            let startsWithCut = (shotIdx > 0) || shot[0].isCut

            // 1. 3-point centered median filter (eliminates single-frame detection glitches with ZERO lag)
            var denoised = [Double](repeating: 0.5, count: shot.count)
            for i in 0..<shot.count {
                if shot.count >= 3 && i > 0 && i < shot.count - 1 {
                    let vals = [shot[i - 1].centerX, shot[i].centerX, shot[i + 1].centerX].sorted()
                    denoised[i] = vals[1]
                } else {
                    denoised[i] = shot[i].centerX
                }
            }

            // 2. Stationary tripod lock: if total horizontal movement across the shot is small (< 7.5%),
            // lock cleanly to the shot's median centerX so seated speakers stay rock-steady with zero drift.
            let minX = denoised.min() ?? 0.5
            let maxX = denoised.max() ?? 0.5
            if (maxX - minX) < 0.075 {
                let sorted = denoised.sorted()
                let medianX = sorted[sorted.count / 2]
                for i in 0..<shot.count {
                    output.append(
                        CropKeyframe(
                            time: shot[i].time,
                            centerX: max(0.0, min(1.0, medianX)),
                            confidence: shot[i].confidence,
                            isCut: (i == 0) ? startsWithCut : false
                        )
                    )
                }
                continue
            }

            // 3. Moving shot: zero-phase symmetric 3-tap smoothing ([0.22, 0.56, 0.22]) so the frame tracks
            // smoothly with ZERO trailing lag.
            let kernel: [Double] = [0.22, 0.56, 0.22]
            for i in 0..<shot.count {
                var sum = 0.0
                var weightSum = 0.0
                for k in -1...1 {
                    let idx = max(0, min(shot.count - 1, i + k))
                    let w = kernel[k + 1]
                    sum += denoised[idx] * w
                    weightSum += w
                }
                let smoothedX = max(0.0, min(1.0, sum / max(1e-6, weightSum)))
                output.append(
                    CropKeyframe(
                        time: shot[i].time,
                        centerX: smoothedX,
                        confidence: shot[i].confidence,
                        isCut: (i == 0) ? startsWithCut : false
                    )
                )
            }
        }
        return output
    }

    // MARK: - Image Preprocessing & Fast Shot-Cut Fingerprinting

    private static func computePixelBufferFingerprint(_ pixelBuffer: CVPixelBuffer) -> [Float] {
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return [] }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard width >= 16 && height >= 16 else { return [] }

        let grid = 16
        var out = [Float](repeating: 0, count: grid * grid * 3)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        let scale: Float = 1.0 / 255.0
        var dst = 0
        for gy in 0..<grid {
            let y = (gy * height + height / 2) / grid
            let row = ptr.advanced(by: y * bytesPerRow)
            for gx in 0..<grid {
                let x = (gx * width + width / 2) / grid
                let px = x * 4
                // BGRA pixel order
                out[dst] = Float(row[px + 2]) * scale
                out[dst + 1] = Float(row[px + 1]) * scale
                out[dst + 2] = Float(row[px]) * scale
                dst += 3
            }
        }
        return out
    }

    private static func coreImageOrientationTransform(for t: CGAffineTransform) -> CGAffineTransform {
        let angle = atan2(t.b, t.a)
        let degrees = Int((angle * 180.0 / .pi).rounded())
        switch (degrees + 360) % 360 {
        case 90: return CGAffineTransform(rotationAngle: -.pi / 2)
        case 180: return CGAffineTransform(rotationAngle: .pi)
        case 270: return CGAffineTransform(rotationAngle: .pi / 2)
        default: return .identity
        }
    }

    private static func medianFloat(_ values: [Float]) -> Float? {
        guard !values.isEmpty else { return nil }
        let s = values.sorted()
        return s[s.count / 2]
    }

    private static func computeFrameFingerprint(_ image: CGImage) -> [Float] {
        let w = 16, h = 16
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        guard let ctx = CGContext(
            data: &rgba, width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w * 4,
            space: colorSpace, bitmapInfo: bitmapInfo
        ) else {
            return []
        }
        ctx.interpolationQuality = .low
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        var out = [Float](repeating: 0, count: w * h * 3)
        var d = 0, s = 0
        for _ in 0..<(w * h) {
            out[d] = Float(rgba[s]) / 255.0
            out[d + 1] = Float(rgba[s + 1]) / 255.0
            out[d + 2] = Float(rgba[s + 2]) / 255.0
            d += 3
            s += 4
        }
        return out
    }

    private static func fingerprintDifference(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count && !a.isEmpty else { return 0 }
        var sum: Float = 0
        for i in 0..<a.count {
            sum += abs(a[i] - b[i])
        }
        return sum / Float(a.count)
    }
}
