import AVFoundation
import CLiteRTBridge
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation

public enum RFDETRReframerError: LocalizedError {
    case runtimeError(String)
    case imagePrepFailed

    public var errorDescription: String? {
        switch self {
        case .runtimeError(let msg): return "RF-DETR LiteRT error: \(msg)"
        case .imagePrepFailed: return "Failed to preprocess video frame for RF-DETR."
        }
    }
}

/// On-device active speaker / person tracking for 9:16 Auto-Reframing powered by
/// `litert-community/MediaPipe-ObjectDetector-RFDETR-Nano` running natively on the
/// Apple Neural Engine (ANE) via LiteRT C API + Apple Core AI (100% single-partition offload),
/// with automatic Metal GPU fallback if ANE is unavailable.
public final class RFDETRReframer: @unchecked Sendable {
    private let lock = NSLock()
    private var env: LiteRtEnvironment?
    private var model: LiteRtModel?
    private var compiledModel: LiteRtCompiledModel?
    private var inputBuffers: [LiteRtTensorBuffer] = []
    private var outputBuffers: [LiteRtTensorBuffer] = []
    private var inputWidth: Int = 320
    private var inputHeight: Int = 320
    private var numQueries: Int = 100
    private var locationOutputIdx: Int = 0
    private var categoryOutputIdx: Int = 1
    private var scoreOutputIdx: Int = 2
    private var activeSpec: LiteClipModelSpec?
    private var activeBackend: HardwareBackend = .ane
    private var isFullyAccelerated: Bool = false
    public var debugSignatureSummary: String = ""

    public init() {}

    deinit {
        unload()
    }

    public func unload() {
        lock.lock()
        let inBufs = inputBuffers
        let outBufs = outputBuffers
        let cm = compiledModel
        let m = model
        let e = env
        inputBuffers = []
        outputBuffers = []
        compiledModel = nil
        model = nil
        env = nil
        activeSpec = nil
        lock.unlock()

        for b in inBufs { LiteRtDestroyTensorBuffer(b) }
        for b in outBufs { LiteRtDestroyTensorBuffer(b) }
        if let cm { LiteRtDestroyCompiledModel(cm) }
        if let m { LiteRtDestroyModel(m) }
        if let e { LiteRtDestroyEnvironment(e) }
    }

    /// Loads RF-DETR Nano prioritizing Apple Neural Engine (ANE), falling back to Metal GPU if needed.
    public func ensureLoaded(
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> (spec: LiteClipModelSpec, backend: HardwareBackend, fullyAccelerated: Bool) {
        lock.lock()
        if compiledModel != nil, let spec = activeSpec {
            let b = activeBackend
            let acc = isFullyAccelerated
            lock.unlock()
            return (spec, b, acc)
        }
        lock.unlock()

        if ModelRegistry.supportsAppleCoreAIANE {
            do {
                let spec = LiteClipModelSpec.rfdetrNanoANE
                let modelURL = try await ModelRegistry.shared.ensureModel(spec, progress: { frac, msg in
                    progress?(frac * 0.6, msg)
                })
                let dispatchDir = try await LiteRTDispatchManager.shared.ensureAppleCoreAIDispatchDirectory { msg in
                    progress?(0.7, msg)
                }
                progress?(0.8, "Compiling RF-DETR Nano on Apple Neural Engine (ANE)...")
                let acc = try await Task.detached(priority: .userInitiated) { [self] in
                    try self.loadModelSync(
                        modelPath: modelURL.path,
                        spec: spec,
                        backend: .ane,
                        dispatchDirPath: dispatchDir.path
                    )
                }.value
                progress?(1.0, "RF-DETR Nano ready on ANE")
                return (spec, .ane, acc)
            } catch {
                // Fall through to Metal GPU variant if ANE compilation fails on a given OS build
                unload()
                progress?(0.5, "ANE unavailable (\(error.localizedDescription)); falling back to Metal GPU...")
            }
        }

        let gpuSpec = LiteClipModelSpec.rfdetrNanoGPU
        let gpuModelURL = try await ModelRegistry.shared.ensureModel(gpuSpec, progress: { frac, msg in
            progress?(0.5 + frac * 0.35, msg)
        })
        progress?(0.9, "Compiling RF-DETR Nano on Metal GPU...")
        let acc = try await Task.detached(priority: .userInitiated) { [self] in
            try self.loadModelSync(
                modelPath: gpuModelURL.path,
                spec: gpuSpec,
                backend: .gpu,
                dispatchDirPath: nil
            )
        }.value
        progress?(1.0, "RF-DETR Nano ready on Metal GPU")
        return (gpuSpec, .gpu, acc)
    }

    private func loadModelSync(
        modelPath: String,
        spec: LiteClipModelSpec,
        backend: HardwareBackend,
        dispatchDirPath: String?
    ) throws -> Bool {
        lock.lock()
        defer { lock.unlock() }

        let cacheDir = ModelRegistry.shared.cacheDir(for: spec.id).path

        var createdEnv: LiteRtEnvironment?
        try cacheDir.withCString { cacheCStr in
            if let dispatchDirPath {
                try dispatchDirPath.withCString { dispatchCStr in
                    var envOpts: [LiteRtEnvOption] = [
                        LiteRtEnvOption(
                            tag: kLiteRtEnvOptionTagDispatchLibraryDir,
                            value: LiteRtAny(type: kLiteRtAnyTypeString, .init(str_value: dispatchCStr))
                        ),
                        LiteRtEnvOption(
                            tag: kLiteRtEnvOptionTagCompilerCacheDir,
                            value: LiteRtAny(type: kLiteRtAnyTypeString, .init(str_value: cacheCStr))
                        )
                    ]
                    let status = LiteRtCreateEnvironment(Int32(envOpts.count), &envOpts, &createdEnv)
                    try Self.check(status, "LiteRtCreateEnvironment(ANE)")
                }
            } else {
                var envOpts: [LiteRtEnvOption] = [
                    LiteRtEnvOption(
                        tag: kLiteRtEnvOptionTagCompilerCacheDir,
                        value: LiteRtAny(type: kLiteRtAnyTypeString, .init(str_value: cacheCStr))
                    )
                ]
                let status = LiteRtCreateEnvironment(Int32(envOpts.count), &envOpts, &createdEnv)
                try Self.check(status, "LiteRtCreateEnvironment(GPU)")
            }
        }
        guard let createdEnv else {
            throw RFDETRReframerError.runtimeError("LiteRtCreateEnvironment returned NULL.")
        }

        var createdModel: LiteRtModel?
        let modelStatus = modelPath.withCString { cPath in
            LiteRtCreateModelFromFile(createdEnv, cPath, &createdModel)
        }
        guard modelStatus == kLiteRtStatusOk, let createdModel else {
            LiteRtDestroyEnvironment(createdEnv)
            throw RFDETRReframerError.runtimeError("LiteRtCreateModelFromFile failed (status \(modelStatus.rawValue)).")
        }

        var options: LiteRtOptions?
        let optStatus = LiteRtCreateOptions(&options)
        guard optStatus == kLiteRtStatusOk, let options else {
            LiteRtDestroyModel(createdModel)
            LiteRtDestroyEnvironment(createdEnv)
            throw RFDETRReframerError.runtimeError("LiteRtCreateOptions failed.")
        }
        defer { LiteRtDestroyOptions(options) }

        let accelMask: Int32
        switch backend {
        case .ane:
            accelMask = Int32(kLiteRtHwAcceleratorNpu.rawValue | kLiteRtHwAcceleratorCpu.rawValue)
        case .gpu:
            accelMask = Int32(kLiteRtHwAcceleratorGpu.rawValue | kLiteRtHwAcceleratorCpu.rawValue)
        case .cpu:
            accelMask = Int32(kLiteRtHwAcceleratorCpu.rawValue)
        }
        try Self.check(LiteRtSetOptionsHardwareAccelerators(options, accelMask), "LiteRtSetOptionsHardwareAccelerators")

        var createdCompiled: LiteRtCompiledModel?
        let cmStatus = LiteRtCreateCompiledModel(createdEnv, createdModel, options, &createdCompiled)
        guard cmStatus == kLiteRtStatusOk, let createdCompiled else {
            LiteRtDestroyModel(createdModel)
            LiteRtDestroyEnvironment(createdEnv)
            throw RFDETRReframerError.runtimeError("LiteRtCreateCompiledModel failed (status \(cmStatus.rawValue)).")
        }

        var fullyAccel = false
        _ = LiteRtCompiledModelIsNonCpuFullyAccelerated(createdCompiled, &fullyAccel)
        if !fullyAccel {
            _ = LiteRtCompiledModelIsFullyAccelerated(createdCompiled, &fullyAccel)
        }

        // Inspect signature 0 inputs and outputs
        var sig: LiteRtSignature?
        try Self.check(LiteRtGetModelSignature(createdModel, 0, &sig), "LiteRtGetModelSignature")
        guard let sig else {
            LiteRtDestroyCompiledModel(createdCompiled)
            LiteRtDestroyModel(createdModel)
            LiteRtDestroyEnvironment(createdEnv)
            throw RFDETRReframerError.runtimeError("Signature 0 missing.")
        }

        var numInputs: Int = 0
        var numOutputs: Int = 0
        try Self.check(LiteRtGetNumSignatureInputs(sig, &numInputs), "LiteRtGetNumSignatureInputs")
        try Self.check(LiteRtGetNumSignatureOutputs(sig, &numOutputs), "LiteRtGetNumSignatureOutputs")

        var inBufs: [LiteRtTensorBuffer] = []
        var detectedH = 320
        var detectedW = 320

        for i in 0..<numInputs {
            var tensor: LiteRtTensor?
            try Self.check(LiteRtGetSignatureInputTensorByIndex(sig, i, &tensor), "GetSignatureInputTensorByIndex")
            var tensorType = LiteRtRankedTensorType()
            try Self.check(LiteRtGetRankedTensorType(tensor, &tensorType), "GetRankedTensorType(input)")
            if i == 0 && tensorType.layout.rank == 4 {
                detectedH = Int(tensorType.layout.dimensions.1)
                detectedW = Int(tensorType.layout.dimensions.2)
            }
            var req: LiteRtTensorBufferRequirements?
            try Self.check(
                LiteRtGetCompiledModelInputBufferRequirements(createdCompiled, 0, i, &req),
                "GetCompiledModelInputBufferRequirements"
            )
            var buf: LiteRtTensorBuffer?
            try Self.check(
                LiteRtCreateManagedTensorBufferFromRequirements(createdEnv, &tensorType, req, &buf),
                "CreateManagedTensorBufferFromRequirements(input)"
            )
            if let buf { inBufs.append(buf) }
        }

        var outBufs: [LiteRtTensorBuffer] = []
        var locIdx = -1
        var catIdx = -1
        var scoreIdx = -1
        var queries = 100
        var sigInfo: [String] = ["in=(\(detectedW)x\(detectedH))"]

        for o in 0..<numOutputs {
            var namePtr: UnsafePointer<CChar>?
            _ = LiteRtGetSignatureOutputName(sig, o, &namePtr)
            let name = namePtr.map { String(cString: $0).lowercased() } ?? ""

            var tensor: LiteRtTensor?
            try Self.check(LiteRtGetSignatureOutputTensorByIndex(sig, o, &tensor), "GetSignatureOutputTensorByIndex")
            var tensorType = LiteRtRankedTensorType()
            try Self.check(LiteRtGetRankedTensorType(tensor, &tensorType), "GetRankedTensorType(output)")

            let rank = Int(tensorType.layout.rank)
            let d0 = Int(tensorType.layout.dimensions.0)
            let d1 = Int(tensorType.layout.dimensions.1)
            let d2 = Int(tensorType.layout.dimensions.2)
            sigInfo.append("out[\(o)]=\(name)[\(d0),\(d1),\(d2)](r=\(rank))")

            if name.contains("loc") || name.contains("box") || (rank == 3 && d2 == 4) {
                locIdx = o
                if d1 > 0 { queries = d1 }
            } else if name.contains("cat") || name.contains("class") {
                catIdx = o
                if d1 > 0 { queries = d1 }
            } else if name.contains("score") || name.contains("conf") {
                scoreIdx = o
                if d1 > 0 { queries = d1 }
            }

            var req: LiteRtTensorBufferRequirements?
            try Self.check(
                LiteRtGetCompiledModelOutputBufferRequirements(createdCompiled, 0, o, &req),
                "GetCompiledModelOutputBufferRequirements"
            )
            var buf: LiteRtTensorBuffer?
            try Self.check(
                LiteRtCreateManagedTensorBufferFromRequirements(createdEnv, &tensorType, req, &buf),
                "CreateManagedTensorBufferFromRequirements(output)"
            )
            if let buf { outBufs.append(buf) }
        }
        // Fallback indices if signature names are generic
        if locIdx < 0 { locIdx = 0 }
        if catIdx < 0 { catIdx = min(1, max(0, numOutputs - 1)) }
        if scoreIdx < 0 { scoreIdx = min(2, max(0, numOutputs - 1)) }
        self.debugSignatureSummary = sigInfo.joined(separator: " | ") + " => loc=\(locIdx) cat=\(catIdx) score=\(scoreIdx)"

        self.env = createdEnv
        self.model = createdModel
        self.compiledModel = createdCompiled
        self.inputBuffers = inBufs
        self.outputBuffers = outBufs
        self.inputWidth = detectedW
        self.inputHeight = detectedH
        self.numQueries = queries
        self.locationOutputIdx = locIdx
        self.categoryOutputIdx = catIdx
        self.scoreOutputIdx = scoreIdx
        self.activeSpec = spec
        self.activeBackend = backend
        self.isFullyAccelerated = fullyAccel

        return fullyAccel
    }

    public struct DetectedObject: Sendable {
        public let category: Int
        public let box: PersonDetection
    }

    /// Runs RF-DETR Nano on a single frame and returns detected `person` bounding boxes sorted by confidence.
    public func detectPeople(in image: CGImage, scoreThreshold: Float = 0.35) throws -> (detections: [PersonDetection], latencyMs: Double) {
        let (all, latencyMs) = try detectObjects(in: image, scoreThreshold: scoreThreshold)
        let people = all.filter { $0.category == 1 }.map { $0.box }
        return (people, latencyMs)
    }

    /// Runs RF-DETR Nano on a single frame and returns all COCO detections for debugging or tracking.
    public func detectObjects(in image: CGImage, scoreThreshold: Float = 0.30) throws -> (detections: [DetectedObject], latencyMs: Double) {
        lock.lock()
        defer { lock.unlock() }

        guard let cm = compiledModel,
              let inBuf = inputBuffers.first,
              outputBuffers.count > max(locationOutputIdx, max(categoryOutputIdx, scoreOutputIdx)) else {
            throw RFDETRReframerError.runtimeError("RF-DETR model is not loaded.")
        }

        let rgbFloats = try Self.preprocessImageToRGB01(image, width: inputWidth, height: inputHeight)

        // Write input tensor
        var inHostPtr: UnsafeMutableRawPointer?
        try Self.check(
            LiteRtLockTensorBuffer(inBuf, &inHostPtr, kLiteRtTensorBufferLockModeWrite),
            "LiteRtLockTensorBuffer(input)"
        )
        guard let inHostPtr else {
            _ = LiteRtUnlockTensorBuffer(inBuf)
            throw RFDETRReframerError.runtimeError("Null input host pointer.")
        }
        rgbFloats.withUnsafeBytes { src in
            if let base = src.baseAddress {
                memcpy(inHostPtr, base, src.count)
            }
        }
        try Self.check(LiteRtUnlockTensorBuffer(inBuf), "LiteRtUnlockTensorBuffer(input)")

        // Run inference on ANE (or Metal GPU)
        let t0 = CFAbsoluteTimeGetCurrent()
        var inArr: [LiteRtTensorBuffer?] = inputBuffers.map { Optional($0) }
        var outArr: [LiteRtTensorBuffer?] = outputBuffers.map { Optional($0) }
        let runStatus = inArr.withUnsafeMutableBufferPointer { inPtr in
            outArr.withUnsafeMutableBufferPointer { outPtr in
                LiteRtRunCompiledModel(
                    cm, 0,
                    inPtr.count, inPtr.baseAddress,
                    outPtr.count, outPtr.baseAddress
                )
            }
        }
        try Self.check(runStatus, "LiteRtRunCompiledModel")
        let latencyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0

        // Read outputs
        let locations = try readFloatOutput(outputBuffers[locationOutputIdx], count: numQueries * 4)
        let categories = try readFloatOutput(outputBuffers[categoryOutputIdx], count: numQueries)
        let scores = try readFloatOutput(outputBuffers[scoreOutputIdx], count: numQueries)

        var objects: [DetectedObject] = []
        for q in 0..<numQueries {
            let score = scores[q]
            if score < scoreThreshold { continue }
            let cat = Int(categories[q].rounded())

            let base = q * 4
            let ymin = Double(max(0, min(1, locations[base])))
            let xmin = Double(max(0, min(1, locations[base + 1])))
            let ymax = Double(max(0, min(1, locations[base + 2])))
            let xmax = Double(max(0, min(1, locations[base + 3])))
            guard xmax > xmin + 0.01 && ymax > ymin + 0.01 else { continue }

            objects.append(DetectedObject(category: cat, box: PersonDetection(minX: xmin, minY: ymin, maxX: xmax, maxY: ymax, score: score)))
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

            let people: [PersonDetection] = allObjects.filter { $0.category == 1 }.map { $0.box }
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

                    let people: [PersonDetection] = allObjects.filter { $0.category == 1 }.map { $0.box }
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

    private static func preprocessImageToRGB01(_ image: CGImage, width: Int, height: Int) throws -> [Float] {
        let bytesPerRow = width * 4
        var rgba = [UInt8](repeating: 0, count: height * bytesPerRow)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        guard let ctx = CGContext(
            data: &rgba,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            throw RFDETRReframerError.imagePrepFailed
        }
        ctx.interpolationQuality = .medium
        ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        var floats = [Float](repeating: 0, count: width * height * 3)
        let scale: Float = 1.0 / 255.0
        var dst = 0
        var src = 0
        let pixelCount = width * height
        for _ in 0..<pixelCount {
            floats[dst] = Float(rgba[src]) * scale
            floats[dst + 1] = Float(rgba[src + 1]) * scale
            floats[dst + 2] = Float(rgba[src + 2]) * scale
            dst += 3
            src += 4
        }
        return floats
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

    private func readFloatOutput(_ buffer: LiteRtTensorBuffer, count: Int) throws -> [Float] {
        var hostPtr: UnsafeMutableRawPointer?
        try Self.check(
            LiteRtLockTensorBuffer(buffer, &hostPtr, kLiteRtTensorBufferLockModeRead),
            "LiteRtLockTensorBuffer(output)"
        )
        defer { _ = LiteRtUnlockTensorBuffer(buffer) }
        guard let hostPtr else {
            throw RFDETRReframerError.runtimeError("Null output host pointer.")
        }
        var packedSize: Int = 0
        _ = LiteRtGetTensorBufferPackedSize(buffer, &packedSize)
        let safeCount = min(count, packedSize > 0 ? packedSize / MemoryLayout<Float>.size : count)
        let typed = hostPtr.bindMemory(to: Float.self, capacity: safeCount)
        return Array(UnsafeBufferPointer(start: typed, count: safeCount))
    }

    private static func check(_ status: LiteRtStatus, _ op: String) throws {
        guard status == kLiteRtStatusOk else {
            throw RFDETRReframerError.runtimeError("\(op) failed with LiteRT status \(status.rawValue).")
        }
    }
}
