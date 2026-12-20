import Foundation

public enum SmartClipModelRole: String, Codable, Sendable {
    case llm = "LLM (Viral Clip Selection)"
    case vision = "Vision (Active Speaker Reframe)"
    case asr = "ASR (Speech Transcription)"
}

public enum ModelCacheLocation: Equatable, Sendable {
    case notDownloaded
    case smartClipOwned(url: URL, modelBytes: Int64, cacheBytes: Int64)
    case sharedExternal(url: URL, modelBytes: Int64, cacheBytes: Int64, sourceApp: String)

    public var isAvailable: Bool {
        switch self {
        case .notDownloaded: return false
        case .smartClipOwned, .sharedExternal: return true
        }
    }

    public var isRemovableBySmartClip: Bool {
        switch self {
        case .smartClipOwned: return true
        case .sharedExternal(_, _, let cacheBytes, _): return cacheBytes > 0
        case .notDownloaded: return false
        }
    }

    public var fileURL: URL? {
        switch self {
        case .notDownloaded: return nil
        case .smartClipOwned(let url, _, _), .sharedExternal(let url, _, _, _): return url
        }
    }

    public var smartClipOwnedBytes: Int64 {
        switch self {
        case .smartClipOwned(_, let m, let c): return m + c
        case .sharedExternal(_, _, let c, _): return c
        case .notDownloaded: return 0
        }
    }
}

public struct SmartClipModelSpec: Identifiable, Hashable, Sendable {
    public let id: String
    public let displayName: String
    public let role: SmartClipModelRole
    public let repoID: String
    public let fileName: String
    public let preferredBackend: HardwareBackend
    public let estimatedBytes: Int64
    public let minimumMacOSMajor: Int
    public let notes: String

    public var downloadURL: URL {
        URL(string: "https://huggingface.co/\(repoID)/resolve/main/\(fileName)")!
    }

    public var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: estimatedBytes, countStyle: .file)
    }

    // MARK: - LLMs (ANE prioritized, GPU for large MoE / fallback)

    public static let gemma4E2BANE4k = SmartClipModelSpec(
        id: "gemma4-e2b-ane-4k",
        displayName: "Gemma 4 E2B (ANE 4K)",
        role: .llm,
        repoID: "litert-community/gemma-4-E2B-it-litert-lm",
        fileName: "gemma-4-E2B-it_coreai_4k.litertlm",
        preferredBackend: .ane,
        estimatedBytes: 3_193_123_456,
        minimumMacOSMajor: 27,
        notes: "Apple Neural Engine via Core AI + MTP speculative decoding"
    )

    public static let gemma4E2BANE32k = SmartClipModelSpec(
        id: "gemma4-e2b-ane-32k",
        displayName: "Gemma 4 E2B (ANE 32K)",
        role: .llm,
        repoID: "litert-community/gemma-4-E2B-it-litert-lm",
        fileName: "gemma-4-E2B-it_coreai_4k_32k.litertlm",
        preferredBackend: .ane,
        estimatedBytes: 3_199_620_000,
        minimumMacOSMajor: 27,
        notes: "Apple Neural Engine via Core AI with 4K-32K context buckets for long videos"
    )

    public static let gemma4E2BGPU = SmartClipModelSpec(
        id: "gemma4-e2b-gpu",
        displayName: "Gemma 4 E2B (Metal GPU)",
        role: .llm,
        repoID: "litert-community/gemma-4-E2B-it-litert-lm",
        fileName: "gemma-4-E2B-it-gpu.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 2_386_870_000,
        minimumMacOSMajor: 15,
        notes: "Metal GPU fallback when Apple Core AI ANE is unavailable"
    )

    public static let gemma4_26B_A4B_GPU = SmartClipModelSpec(
        id: "gemma4-26b-a4b-gpu",
        displayName: "Gemma 4 26B-A4B (Metal GPU)",
        role: .llm,
        repoID: "litert-community/gemma-4-26B-A4B-it-litert-lm",
        fileName: "gemma-4-26B-A4B-it-gpu.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 16_655_429_236,
        minimumMacOSMajor: 15,
        notes: "Gemma 4 26B MoE (4B active) on Metal GPU with MTP speculative decoding & up to 256K context (24GB+ Mac)"
    )

    public static let qwen4_35B_A3B_Q2_GPU = SmartClipModelSpec(
        id: "qwen4-35b-a3b-q2-gpu",
        displayName: "Qwen4 35B-A3B Q2 (Metal GPU)",
        role: .llm,
        repoID: "litert-community/Qwen4-35B-A3B",
        fileName: "qwen4-35b-a3b-q2.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 21_993_537_536,
        minimumMacOSMajor: 15,
        notes: "Compact Q2 (~10 GiB GPU VRAM, demand-paged PLE) for 16GB+ Apple Silicon Macs"
    )

    public static let qwen4_35B_A3B_Q3_GPU = SmartClipModelSpec(
        id: "qwen4-35b-a3b-q3-gpu",
        displayName: "Qwen4 35B-A3B Q3 (Metal GPU)",
        role: .llm,
        repoID: "litert-community/Qwen4-35B-A3B",
        fileName: "qwen4-35b-a3b-q3.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 26_758_283_264,
        minimumMacOSMajor: 15,
        notes: "Balanced Q3 (~14.1 GiB GPU VRAM) with long context for 24GB+ Apple Silicon Macs"
    )

    public static let qwen4_35B_A3B_Q4_GPU = SmartClipModelSpec(
        id: "qwen4-35b-a3b-q4-gpu",
        displayName: "Qwen4 35B-A3B Q4 (Metal GPU)",
        role: .llm,
        repoID: "litert-community/Qwen4-35B-A3B",
        fileName: "qwen4-35b-a3b.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 29_401_530_368,
        minimumMacOSMajor: 15,
        notes: "Highest-quality Q4 (~16.9 GiB GPU VRAM) with long context for 32GB+ Apple Silicon Macs"
    )

    // MARK: - Vision (ANE prioritized)

    public static let rfdetrNanoANE = SmartClipModelSpec(
        id: "rfdetr-nano-ane",
        displayName: "RF-DETR Nano 320 (ANE)",
        role: .vision,
        repoID: "litert-community/MediaPipe-ObjectDetector-RFDETR-Nano",
        fileName: "rfdetr_nano_ane_apple_silicon_320_q100.tflite",
        preferredBackend: .ane,
        estimatedBytes: 56_940_000,
        minimumMacOSMajor: 27,
        notes: "100% single-partition ANE person detector for 9:16 active speaker reframing"
    )

    public static let rfdetrNanoGPU = SmartClipModelSpec(
        id: "rfdetr-nano-gpu",
        displayName: "RF-DETR Nano 320 (Metal GPU)",
        role: .vision,
        repoID: "litert-community/MediaPipe-ObjectDetector-RFDETR-Nano",
        fileName: "rfdetr_nano_gpu_320_q100_fp16.tflite",
        preferredBackend: .gpu,
        estimatedBytes: 58_200_000,
        minimumMacOSMajor: 15,
        notes: "Metal GPU fallback person detector for 9:16 active speaker reframing"
    )

    // MARK: - ASR (Metal GPU - ANE N/A on litert-community)

    public static let qwen3ASR17BGPU = SmartClipModelSpec(
        id: "qwen3-asr-1.7b-gpu",
        displayName: "Qwen3-ASR 1.7B (Metal GPU)",
        role: .asr,
        repoID: "litert-community/Qwen3-ASR-1.7B",
        fileName: "Qwen3-ASR-1.7B.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 2_693_267_456,
        minimumMacOSMajor: 15,
        notes: "Multilingual ASR (30 languages) on Metal GPU via LiteRT-LM (ANE N/A)"
    )

    public static var defaultStack: [SmartClipModelSpec] {
        let supportsANE = ModelRegistry.supportsAppleCoreAIANE
        return [
            supportsANE ? .gemma4E2BANE4k : .gemma4E2BGPU,
            supportsANE ? .rfdetrNanoANE : .rfdetrNanoGPU,
            .qwen3ASR17BGPU
        ]
    }

    public static let allSpecs: [SmartClipModelSpec] = [
        .gemma4E2BANE4k,
        .gemma4E2BANE32k,
        .gemma4E2BGPU,
        .gemma4_26B_A4B_GPU,
        .qwen4_35B_A3B_Q2_GPU,
        .qwen4_35B_A3B_Q3_GPU,
        .qwen4_35B_A3B_Q4_GPU,
        .rfdetrNanoANE,
        .rfdetrNanoGPU,
        .qwen3ASR17BGPU
    ]

    public static func spec(withID rawID: String) -> SmartClipModelSpec? {
        let key = rawID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let direct = allSpecs.first(where: { $0.id.lowercased() == key }) {
            return direct
        }
        if let llm = ClipLLMOption.parseCLI(key) {
            return allSpecs.first(where: { $0.id == llm.rawValue })
        }
        return nil
    }
}

public enum ModelRegistryError: LocalizedError {
    case downloadFailed(String)
    case modelNotOwnedBySmartClip(String)

    public var errorDescription: String? {
        switch self {
        case .downloadFailed(let detail):
            return "Model download failed: \(detail)"
        case .modelNotOwnedBySmartClip(let detail):
            return detail
        }
    }
}

public final class ModelRegistry: @unchecked Sendable {
    public static let shared = ModelRegistry()

    public let rootURL: URL
    public let modelsDirURL: URL
    public let cacheDirURL: URL
    public let dispatchDirURL: URL
    public let exportsDirURL: URL

    /// Optional read-only shared cache directories (e.g. sibling WhisperSub app cache)
    /// so identical `litert-community` weights are not downloaded twice on the same Mac.
    private let sharedReadOnlySources: [(appName: String, modelsDir: URL)]

    public static var supportsAppleCoreAIANE: Bool {
        ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 27
    }

    public init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.rootURL = appSupport.appendingPathComponent("SmartClip", isDirectory: true)
        self.modelsDirURL = rootURL.appendingPathComponent("models", isDirectory: true)
        self.cacheDirURL = rootURL.appendingPathComponent("litert_cache", isDirectory: true)
        self.dispatchDirURL = rootURL.appendingPathComponent("litert_dispatch", isDirectory: true)

        let moviesDir = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.exportsDirURL = moviesDir.appendingPathComponent("SmartClip", isDirectory: true)

        let whisperSubModels = appSupport
            .appendingPathComponent("WhisperSub", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        self.sharedReadOnlySources = [("WhisperSub", whisperSubModels)]

        try? FileManager.default.createDirectory(at: modelsDirURL, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: cacheDirURL, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: dispatchDirURL, withIntermediateDirectories: true)
        try? FileManager.default.createDirectory(at: exportsDirURL, withIntermediateDirectories: true)
    }

    public func cacheDir(for modelID: String) -> URL {
        let dir = cacheDirURL.appendingPathComponent(modelID, isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    public func spec(for option: ClipLLMOption) -> SmartClipModelSpec {
        switch option {
        case .gemma4E2BANE4k:
            return Self.supportsAppleCoreAIANE ? .gemma4E2BANE4k : .gemma4E2BGPU
        case .gemma4E2BANE32k:
            return Self.supportsAppleCoreAIANE ? .gemma4E2BANE32k : .gemma4E2BGPU
        case .gemma4E2BGPU:
            return .gemma4E2BGPU
        case .gemma4_26B_A4B_GPU:
            return .gemma4_26B_A4B_GPU
        case .qwen4_35B_A3B_Q2_GPU:
            return .qwen4_35B_A3B_Q2_GPU
        case .qwen4_35B_A3B_Q3_GPU:
            return .qwen4_35B_A3B_Q3_GPU
        case .qwen4_35B_A3B_Q4_GPU:
            return .qwen4_35B_A3B_Q4_GPU
        }
    }

    public func preferredVisionSpec() -> SmartClipModelSpec {
        Self.supportsAppleCoreAIANE ? .rfdetrNanoANE : .rfdetrNanoGPU
    }

    public func preferredASRSpec() -> SmartClipModelSpec {
        .qwen3ASR17BGPU
    }

    public func ownedModelFileURL(for spec: SmartClipModelSpec) -> URL {
        modelsDirURL
            .appendingPathComponent(spec.repoID, isDirectory: true)
            .appendingPathComponent(spec.fileName, isDirectory: false)
    }

    /// Inspects whether `spec` is cached in SmartClip's own storage, reused from a shared sibling app, or not downloaded.
    public func cacheLocation(for spec: SmartClipModelSpec) -> ModelCacheLocation {
        let minValidSize: Int64 = max(1_000_000, spec.estimatedBytes / 2)
        let compiledCacheBytes = directorySizeBytes(cacheDirURL.appendingPathComponent(spec.id, isDirectory: true))

        let primary = ownedModelFileURL(for: spec)
        if let sz = validFileSize(primary, minBytes: minValidSize) {
            return .smartClipOwned(url: primary, modelBytes: sz, cacheBytes: compiledCacheBytes)
        }

        for source in sharedReadOnlySources {
            let candidate = source.modelsDir
                .appendingPathComponent(spec.repoID, isDirectory: true)
                .appendingPathComponent(spec.fileName, isDirectory: false)
            if let sz = validFileSize(candidate, minBytes: minValidSize) {
                return .sharedExternal(url: candidate, modelBytes: sz, cacheBytes: compiledCacheBytes, sourceApp: source.appName)
            }
        }
        return .notDownloaded
    }

    /// Returns an existing local file URL for `spec` if already downloaded in SmartClip's cache
    /// or in a shared local `litert-community` cache.
    public func localModelURL(for spec: SmartClipModelSpec) -> URL? {
        cacheLocation(for: spec).fileURL
    }

    public func isDownloaded(_ spec: SmartClipModelSpec) -> Bool {
        cacheLocation(for: spec).isAvailable
    }

    /// Removes a downloaded model file owned by SmartClip along with its compiled LiteRT cache (and any sidecar `.xnnpack_cache` files).
    /// Returns the total bytes freed. Does NOT delete files owned by external sibling apps.
    @discardableResult
    public func removeModel(_ spec: SmartClipModelSpec) throws -> Int64 {
        let fm = FileManager.default
        var freedBytes: Int64 = 0

        let ownedFile = ownedModelFileURL(for: spec)
        let repoFolder = ownedFile.deletingLastPathComponent()

        if fm.fileExists(atPath: ownedFile.path) {
            freedBytes += fileSizeBytes(ownedFile)
            try fm.removeItem(at: ownedFile)
            // Also clean up any LiteRT sidecar cache files next to the model (e.g. `*.xnnpack_cache`)
            if let siblings = try? fm.contentsOfDirectory(at: repoFolder, includingPropertiesForKeys: nil) {
                for item in siblings where item.lastPathComponent.hasPrefix(spec.fileName) {
                    freedBytes += fileSizeBytes(item)
                    try? fm.removeItem(at: item)
                }
            }
            pruneEmptyDirectories(startingAt: repoFolder, stoppingAt: modelsDirURL)
        }

        // Remove SmartClip's compiled LiteRT cache for this model ID
        freedBytes += clearCompiledCache(for: spec.id)

        if freedBytes == 0 {
            if case .sharedExternal(_, _, _, let sourceApp) = cacheLocation(for: spec) {
                throw ModelRegistryError.modelNotOwnedBySmartClip(
                    "\(spec.displayName) is shared read-only from \(sourceApp) and was not deleted so \(sourceApp) stays intact."
                )
            }
        }
        return freedBytes
    }

    /// Removes only the compiled LiteRT cache directory (`litert_cache/<modelID>`).
    @discardableResult
    public func clearCompiledCache(for modelID: String) -> Int64 {
        let dir = cacheDirURL.appendingPathComponent(modelID, isDirectory: true)
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.path) else { return 0 }
        let bytes = directorySizeBytes(dir)
        try? fm.removeItem(at: dir)
        return bytes
    }

    /// Removes all downloaded models and compiled caches owned by SmartClip.
    @discardableResult
    public func removeAllOwnedModels() throws -> Int64 {
        var totalFreed: Int64 = 0
        for spec in SmartClipModelSpec.allSpecs {
            let loc = cacheLocation(for: spec)
            switch loc {
            case .smartClipOwned:
                totalFreed += (try? removeModel(spec)) ?? 0
            case .sharedExternal(_, _, let cacheBytes, _) where cacheBytes > 0:
                totalFreed += clearCompiledCache(for: spec.id)
            default:
                continue
            }
        }
        return totalFreed
    }

    /// Total bytes currently used on disk by SmartClip-owned model weights and compiled LiteRT caches.
    public func totalOwnedStorageBytes() -> Int64 {
        directorySizeBytes(modelsDirURL) + directorySizeBytes(cacheDirURL)
    }

    private func validFileSize(_ url: URL, minBytes: Int64) -> Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber,
              size.int64Value >= minBytes else {
            return nil
        }
        return size.int64Value
    }

    private func fileSizeBytes(_ url: URL) -> Int64 {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber else {
            return 0
        }
        return size.int64Value
    }

    private func directorySizeBytes(_ dir: URL) -> Int64 {
        let fm = FileManager.default
        guard fm.fileExists(atPath: dir.path),
              let enumerator = fm.enumerator(
                at: dir,
                includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
                options: [.skipsHiddenFiles]
              ) else {
            return 0
        }
        var total: Int64 = 0
        for case let fileURL as URL in enumerator {
            guard let vals = try? fileURL.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                  vals.isRegularFile == true,
                  let sz = vals.fileSize else { continue }
            total += Int64(sz)
        }
        return total
    }

    private func pruneEmptyDirectories(startingAt dir: URL, stoppingAt root: URL) {
        let fm = FileManager.default
        var current = dir.standardizedFileURL
        let rootStd = root.standardizedFileURL
        while current.path.hasPrefix(rootStd.path) && current.path != rootStd.path {
            let contents = (try? fm.contentsOfDirectory(atPath: current.path)) ?? []
            if contents.isEmpty {
                try? fm.removeItem(at: current)
                current = current.deletingLastPathComponent()
            } else {
                break
            }
        }
    }

    /// Ensures the model exists locally, downloading from Hugging Face `litert-community` if needed.
    public func ensureModel(
        _ spec: SmartClipModelSpec,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> URL {
        if let existing = localModelURL(for: spec) {
            progress?(1.0, "Using cached \(spec.displayName)")
            return existing
        }

        let destFolder = modelsDirURL.appendingPathComponent(spec.repoID, isDirectory: true)
        try FileManager.default.createDirectory(at: destFolder, withIntermediateDirectories: true)
        let destinationURL = destFolder.appendingPathComponent(spec.fileName, isDirectory: false)

        progress?(0.0, "Downloading \(spec.displayName) (\(spec.formattedSize))...")

        let delegate = ModelFileDownloadDelegate(expectedBytes: spec.estimatedBytes) { written, total in
            let denom = total > 0 ? Double(total) : Double(max(1, spec.estimatedBytes))
            let frac = max(0.0, min(1.0, Double(written) / denom))
            let writtenMB = Double(written) / (1024.0 * 1024.0)
            let totalMB = denom / (1024.0 * 1024.0)
            progress?(frac, String(format: "Downloading %@ (%.0f / %.0f MB)", spec.displayName, writtenMB, totalMB))
        }
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 7200
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        let tempURL = try await delegate.download(using: session, from: spec.downloadURL)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        if FileManager.default.fileExists(atPath: destinationURL.path) {
            try FileManager.default.removeItem(at: destinationURL)
        }
        try FileManager.default.moveItem(at: tempURL, to: destinationURL)
        progress?(1.0, "Downloaded \(spec.displayName)")
        return destinationURL
    }
}

private final class ModelFileDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let expectedBytes: Int64
    private let onProgress: @Sendable (Int64, Int64) -> Void
    private var continuation: CheckedContinuation<URL, Error>?
    private let lock = NSLock()
    private var lastReportedTime: CFAbsoluteTime = 0

    init(expectedBytes: Int64, onProgress: @escaping @Sendable (Int64, Int64) -> Void) {
        self.expectedBytes = expectedBytes
        self.onProgress = onProgress
    }

    func download(using session: URLSession, from url: URL) async throws -> URL {
        try await withCheckedThrowingContinuation { cont in
            lock.lock()
            self.continuation = cont
            lock.unlock()
            let task = session.downloadTask(with: url)
            task.resume()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastReportedTime >= 0.15 || totalBytesWritten == totalBytesExpectedToWrite {
            lastReportedTime = now
            onProgress(totalBytesWritten, totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : expectedBytes)
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        lock.lock()
        let cont = continuation
        continuation = nil
        lock.unlock()
        guard let cont else { return }

        if let http = downloadTask.response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            cont.resume(throwing: ModelRegistryError.downloadFailed("HTTP \(http.statusCode)"))
            return
        }

        let preserved = FileManager.default.temporaryDirectory
            .appendingPathComponent("smartclip_dl_\(UUID().uuidString)")
        do {
            try FileManager.default.moveItem(at: location, to: preserved)
            cont.resume(returning: preserved)
        } catch {
            cont.resume(throwing: error)
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        guard let error else { return }
        lock.lock()
        let cont = continuation
        continuation = nil
        lock.unlock()
        cont?.resume(throwing: error)
    }
}
