import Foundation

public enum LiteClipModelRole: String, Codable, Sendable {
    case llm = "LLM (Viral Clip Selection)"
    case asr = "ASR (Speech Transcription)"
    case vision = "Vision (Active Speaker Reframe)"
}

public enum ModelCacheLocation: Equatable, Sendable {
    case notDownloaded
    case liteClipOwned(url: URL, modelBytes: Int64, cacheBytes: Int64)
    case sharedExternal(url: URL, modelBytes: Int64, cacheBytes: Int64, sourceApp: String)

    public var isAvailable: Bool {
        switch self {
        case .notDownloaded: return false
        case .liteClipOwned, .sharedExternal: return true
        }
    }

    public var isRemovableByLiteClip: Bool {
        switch self {
        case .liteClipOwned: return true
        case .sharedExternal(_, _, let cacheBytes, _): return cacheBytes > 0
        case .notDownloaded: return false
        }
    }

    public var fileURL: URL? {
        switch self {
        case .notDownloaded: return nil
        case .liteClipOwned(let url, _, _), .sharedExternal(let url, _, _, _): return url
        }
    }

    public var liteClipOwnedBytes: Int64 {
        switch self {
        case .liteClipOwned(_, let m, let c): return m + c
        case .sharedExternal(_, _, let c, _): return c
        case .notDownloaded: return 0
        }
    }
}

public struct LiteClipModelSpec: Identifiable, Hashable, Sendable {
    public let id: String
    public let displayName: String
    public let role: LiteClipModelRole
    public let repoID: String
    public let fileName: String
    public let isDirectoryBundle: Bool
    public let preferredBackend: HardwareBackend
    public let estimatedBytes: Int64
    public let minimumMacOSMajor: Int
    public let notes: String

    public init(
        id: String,
        displayName: String,
        role: LiteClipModelRole,
        repoID: String,
        fileName: String,
        isDirectoryBundle: Bool = false,
        preferredBackend: HardwareBackend,
        estimatedBytes: Int64,
        minimumMacOSMajor: Int,
        notes: String
    ) {
        self.id = id
        self.displayName = displayName
        self.role = role
        self.repoID = repoID
        self.fileName = fileName
        self.isDirectoryBundle = isDirectoryBundle
        self.preferredBackend = preferredBackend
        self.estimatedBytes = estimatedBytes
        self.minimumMacOSMajor = minimumMacOSMajor
        self.notes = notes
    }

    public var downloadURL: URL {
        URL(string: "https://huggingface.co/\(repoID)/resolve/main/\(fileName)")!
    }

    public var formattedSize: String {
        ByteCountFormatter.string(fromByteCount: estimatedBytes, countStyle: .file)
    }

    // MARK: - LLMs (Gemma 4 on Metal GPU with MTP speculative decoding)

    public static let gemma4_26B_A4B_GPU = LiteClipModelSpec(
        id: "gemma4-26b-a4b-gpu",
        displayName: "Gemma 4 26B-A4B (Metal GPU)",
        role: .llm,
        repoID: "litert-community/gemma-4-26B-A4B-it-litert-lm",
        fileName: "gemma-4-26B-A4B-it-gpu.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 16_655_429_236,
        minimumMacOSMajor: 15,
        notes: "Gemma 4 26B MoE (4B active) on Metal GPU with MTP speculative decoding & up to 256K context"
    )

    public static let gemma4_31B_GPU = LiteClipModelSpec(
        id: "gemma4-31b-gpu",
        displayName: "Gemma 4 31B (Metal GPU)",
        role: .llm,
        repoID: "litert-community/gemma-4-31B-it-litert-lm",
        fileName: "gemma-4-31B-it-gpu.litertlm",
        preferredBackend: .gpu,
        estimatedBytes: 20_129_961_588,
        minimumMacOSMajor: 15,
        notes: "Gemma 4 31B dense model on Metal GPU with MTP speculative decoding & up to 256K context (32GB+ Mac)"
    )

    // MARK: - ASR (Qwen3-ASR 0.6B on Apple Neural Engine via Core AI)

    public static let qwen3ASR06BANE = LiteClipModelSpec(
        id: "qwen3-asr-0.6b-ane",
        displayName: "Qwen3-ASR 0.6B (ANE)",
        role: .asr,
        repoID: Qwen3CoreAIModelLayout.repoID,
        fileName: "v1/qwen3-asr-0.6b",
        isDirectoryBundle: true,
        preferredBackend: .ane,
        estimatedBytes: Qwen3CoreAIModelLayout.totalEstimatedBytes,
        minimumMacOSMajor: 27,
        notes: "Apple Neural Engine via macOS 27 Core AI (~20x real-time multilingual speech-to-text)"
    )

    // MARK: - Vision (RF-DETR Nano 320 on ANE with Metal GPU fallback)

    public static let rfdetrNanoANE = LiteClipModelSpec(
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

    public static let rfdetrNanoGPU = LiteClipModelSpec(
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

    public static var defaultStack: [LiteClipModelSpec] {
        let supportsANE = ModelRegistry.supportsAppleCoreAIANE
        return [
            .gemma4_26B_A4B_GPU,
            .qwen3ASR06BANE,
            supportsANE ? .rfdetrNanoANE : .rfdetrNanoGPU
        ]
    }

    public static let allSpecs: [LiteClipModelSpec] = [
        .gemma4_26B_A4B_GPU,
        .gemma4_31B_GPU,
        .qwen3ASR06BANE,
        .rfdetrNanoANE
    ]

    public static func spec(withID rawID: String) -> LiteClipModelSpec? {
        let key = rawID.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let direct = allSpecs.first(where: { $0.id.lowercased() == key }) {
            return direct
        }
        if key == "qwen3-asr" || key == "asr" || key == "qwen3-asr-0.6b" {
            return .qwen3ASR06BANE
        }
        if let llm = ClipLLMOption.parseCLI(key) {
            return allSpecs.first(where: { $0.id == llm.rawValue })
        }
        return nil
    }
}

public enum ModelRegistryError: LocalizedError {
    case downloadFailed(String)
    case modelNotOwnedByLiteClip(String)

    public var errorDescription: String? {
        switch self {
        case .downloadFailed(let detail):
            return "Model download failed: \(detail)"
        case .modelNotOwnedByLiteClip(let detail):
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

    /// Optional read-only shared cache directories so identical weights already downloaded
    /// on this Mac are reused without duplicate downloads.
    private let sharedReadOnlySources: [(appName: String, modelsDir: URL)]

    public static var supportsAppleCoreAIANE: Bool {
        ProcessInfo.processInfo.operatingSystemVersion.majorVersion >= 27
    }

    public init() {
        let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.rootURL = appSupport.appendingPathComponent("LiteClip", isDirectory: true)
        self.modelsDirURL = rootURL.appendingPathComponent("models", isDirectory: true)
        self.cacheDirURL = rootURL.appendingPathComponent("litert_cache", isDirectory: true)
        self.dispatchDirURL = rootURL.appendingPathComponent("litert_dispatch", isDirectory: true)

        let moviesDir = FileManager.default.urls(for: .moviesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        self.exportsDirURL = moviesDir.appendingPathComponent("LiteClip", isDirectory: true)

        let whisperSubModels = appSupport
            .appendingPathComponent("WhisperSub", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        let legacySmartClipModels = appSupport
            .appendingPathComponent("SmartClip", isDirectory: true)
            .appendingPathComponent("models", isDirectory: true)
        self.sharedReadOnlySources = [
            ("WhisperSub", whisperSubModels),
            ("SmartClip", legacySmartClipModels)
        ]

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

    public func spec(for option: ClipLLMOption) -> LiteClipModelSpec {
        switch option {
        case .gemma4_26B_A4B_GPU:
            return .gemma4_26B_A4B_GPU
        case .gemma4_31B_GPU:
            return .gemma4_31B_GPU
        }
    }

    public func preferredVisionSpec() -> LiteClipModelSpec {
        Self.supportsAppleCoreAIANE ? .rfdetrNanoANE : .rfdetrNanoGPU
    }

    public func preferredASRSpec() -> LiteClipModelSpec {
        .qwen3ASR06BANE
    }

    public func ownedModelFileURL(for spec: LiteClipModelSpec) -> URL {
        let repoDir = modelsDirURL.appendingPathComponent(spec.repoID, isDirectory: true)
        if spec.isDirectoryBundle {
            return repoDir
        }
        return repoDir.appendingPathComponent(spec.fileName, isDirectory: false)
    }

    /// Inspects whether `spec` is cached in LiteClip's own storage, reused from a shared local cache, or not downloaded.
    public func cacheLocation(for spec: LiteClipModelSpec) -> ModelCacheLocation {
        let compiledCacheBytes = directorySizeBytes(cacheDirURL.appendingPathComponent(spec.id, isDirectory: true))

        if spec.isDirectoryBundle {
            let primaryDir = ownedModelFileURL(for: spec)
            if isCompleteBundle(spec, at: primaryDir) {
                return .liteClipOwned(
                    url: primaryDir,
                    modelBytes: directorySizeBytes(primaryDir),
                    cacheBytes: compiledCacheBytes
                )
            }
            for source in sharedReadOnlySources {
                let candidateDir = source.modelsDir.appendingPathComponent(spec.repoID, isDirectory: true)
                if isCompleteBundle(spec, at: candidateDir) {
                    return .sharedExternal(
                        url: candidateDir,
                        modelBytes: directorySizeBytes(candidateDir),
                        cacheBytes: compiledCacheBytes,
                        sourceApp: source.appName
                    )
                }
            }
            return .notDownloaded
        }

        let minValidSize: Int64 = max(1_000_000, spec.estimatedBytes / 2)
        let primary = ownedModelFileURL(for: spec)
        if let sz = validFileSize(primary, minBytes: minValidSize) {
            return .liteClipOwned(url: primary, modelBytes: sz, cacheBytes: compiledCacheBytes)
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

    /// Returns an existing local URL (file or bundle folder) for `spec` if already cached locally.
    public func localModelURL(for spec: LiteClipModelSpec) -> URL? {
        cacheLocation(for: spec).fileURL
    }

    public func isDownloaded(_ spec: LiteClipModelSpec) -> Bool {
        cacheLocation(for: spec).isAvailable
    }

    /// Removes a downloaded model owned by LiteClip along with its compiled LiteRT cache.
    /// Returns the total bytes freed. Does NOT delete files owned by external apps.
    @discardableResult
    public func removeModel(_ spec: LiteClipModelSpec) throws -> Int64 {
        let fm = FileManager.default
        var freedBytes: Int64 = 0

        let ownedPath = ownedModelFileURL(for: spec)
        if fm.fileExists(atPath: ownedPath.path) {
            if spec.isDirectoryBundle {
                freedBytes += directorySizeBytes(ownedPath)
                try fm.removeItem(at: ownedPath)
                pruneEmptyDirectories(startingAt: ownedPath.deletingLastPathComponent(), stoppingAt: modelsDirURL)
            } else {
                let repoFolder = ownedPath.deletingLastPathComponent()
                freedBytes += fileSizeBytes(ownedPath)
                try fm.removeItem(at: ownedPath)
                // Clean up any LiteRT sidecar cache files next to the model (e.g. `*.xnnpack_cache`)
                if let siblings = try? fm.contentsOfDirectory(at: repoFolder, includingPropertiesForKeys: nil) {
                    for item in siblings where item.lastPathComponent.hasPrefix(spec.fileName) {
                        freedBytes += fileSizeBytes(item)
                        try? fm.removeItem(at: item)
                    }
                }
                pruneEmptyDirectories(startingAt: repoFolder, stoppingAt: modelsDirURL)
            }
        }

        freedBytes += clearCompiledCache(for: spec.id)

        if freedBytes == 0 {
            if case .sharedExternal(_, _, _, let sourceApp) = cacheLocation(for: spec) {
                throw ModelRegistryError.modelNotOwnedByLiteClip(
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

    /// Removes all downloaded models and compiled caches owned by LiteClip.
    @discardableResult
    public func removeAllOwnedModels() throws -> Int64 {
        var totalFreed: Int64 = 0
        for spec in LiteClipModelSpec.allSpecs {
            let loc = cacheLocation(for: spec)
            switch loc {
            case .liteClipOwned:
                totalFreed += (try? removeModel(spec)) ?? 0
            case .sharedExternal(_, _, let cacheBytes, _) where cacheBytes > 0:
                totalFreed += clearCompiledCache(for: spec.id)
            default:
                continue
            }
        }
        return totalFreed
    }

    /// Total bytes currently used on disk by LiteClip-owned model weights and compiled caches.
    public func totalOwnedStorageBytes() -> Int64 {
        directorySizeBytes(modelsDirURL) + directorySizeBytes(cacheDirURL)
    }

    private func isCompleteBundle(_ spec: LiteClipModelSpec, at dir: URL) -> Bool {
        if spec.id == LiteClipModelSpec.qwen3ASR06BANE.id {
            return Qwen3CoreAIModelLayout.isComplete(in: dir)
        }
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: dir.path, isDirectory: &isDir) && isDir.boolValue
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

    /// Ensures the model exists locally, downloading from Hugging Face if needed.
    public func ensureModel(
        _ spec: LiteClipModelSpec,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws -> URL {
        if let existing = localModelURL(for: spec) {
            progress?(1.0, "Using cached \(spec.displayName)")
            return existing
        }

        if spec.isDirectoryBundle && spec.id == LiteClipModelSpec.qwen3ASR06BANE.id {
            return try await downloadQwen3CoreAIBundle(spec: spec, progress: progress)
        }

        let destFolder = modelsDirURL.appendingPathComponent(spec.repoID, isDirectory: true)
        try FileManager.default.createDirectory(at: destFolder, withIntermediateDirectories: true)
        let destinationURL = destFolder.appendingPathComponent(spec.fileName, isDirectory: false)

        progress?(0.0, "Downloading \(spec.displayName) (\(spec.formattedSize))...")
        try await downloadSingleFile(
            from: spec.downloadURL,
            to: destinationURL,
            expectedBytes: spec.estimatedBytes,
            displayName: spec.displayName,
            progress: progress
        )
        progress?(1.0, "Downloaded \(spec.displayName)")
        return destinationURL
    }

    private func downloadQwen3CoreAIBundle(
        spec: LiteClipModelSpec,
        progress: (@Sendable (Double, String) -> Void)?
    ) async throws -> URL {
        let fm = FileManager.default
        let destFolder = ownedModelFileURL(for: spec)
        try fm.createDirectory(at: destFolder, withIntermediateDirectories: true)

        let totalExpected = Double(max(1, Qwen3CoreAIModelLayout.totalEstimatedBytes))
        var completedBytes: Int64 = 0

        progress?(0.0, "Downloading \(spec.displayName) (\(spec.formattedSize))...")

        for item in Qwen3CoreAIModelLayout.manifestFiles {
            try Task.checkCancellation()
            let destURL = destFolder.appendingPathComponent(item.relativePath)
            if let attrs = try? fm.attributesOfItem(atPath: destURL.path),
               let size = attrs[.size] as? NSNumber,
               size.int64Value >= max(1, item.estimatedBytes - 64) {
                completedBytes += item.estimatedBytes
                let frac = min(0.99, Double(completedBytes) / totalExpected)
                progress?(frac, "Downloading \(spec.displayName)...")
                continue
            }

            try fm.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            guard let remoteURL = URL(string: "\(Qwen3CoreAIModelLayout.baseHFPath)/\(item.relativePath)") else {
                throw ModelRegistryError.downloadFailed("Invalid download URL for \(item.relativePath)")
            }

            let baseDone = completedBytes
            let fileEst = item.estimatedBytes
            try await downloadSingleFile(
                from: remoteURL,
                to: destURL,
                expectedBytes: fileEst,
                displayName: spec.displayName,
                progress: { fileFrac, _ in
                    let done = Double(baseDone) + fileFrac * Double(fileEst)
                    let overall = max(0.0, min(0.99, done / totalExpected))
                    let doneMB = done / (1024.0 * 1024.0)
                    let totalMB = totalExpected / (1024.0 * 1024.0)
                    progress?(overall, String(format: "Downloading %@ (%.0f / %.0f MB)", spec.displayName, doneMB, totalMB))
                }
            )
            completedBytes += item.estimatedBytes
        }

        progress?(1.0, "Downloaded \(spec.displayName)")
        return destFolder
    }

    private func downloadSingleFile(
        from remoteURL: URL,
        to destinationURL: URL,
        expectedBytes: Int64,
        displayName: String,
        progress: (@Sendable (Double, String) -> Void)?
    ) async throws {
        let delegate = ModelFileDownloadDelegate(expectedBytes: expectedBytes) { written, total in
            let denom = total > 0 ? Double(total) : Double(max(1, expectedBytes))
            let frac = max(0.0, min(1.0, Double(written) / denom))
            let writtenMB = Double(written) / (1024.0 * 1024.0)
            let totalMB = denom / (1024.0 * 1024.0)
            progress?(frac, String(format: "Downloading %@ (%.0f / %.0f MB)", displayName, writtenMB, totalMB))
        }
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 120
        config.timeoutIntervalForResource = 7200
        let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        let tempURL = try await delegate.download(using: session, from: remoteURL)
        defer { try? FileManager.default.removeItem(at: tempURL) }

        if FileManager.default.fileExists(atPath: destinationURL.path) {
            try FileManager.default.removeItem(at: destinationURL)
        }
        try FileManager.default.moveItem(at: tempURL, to: destinationURL)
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
            .appendingPathComponent("liteclip_dl_\(UUID().uuidString)")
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
