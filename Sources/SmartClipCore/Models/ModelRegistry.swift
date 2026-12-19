import Foundation

public enum SmartClipModelRole: String, Codable, Sendable {
    case llm = "LLM (Viral Clip Selection)"
    case vision = "Vision (Active Speaker Reframe)"
    case asr = "ASR (Speech Transcription)"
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
        .rfdetrNanoANE,
        .rfdetrNanoGPU,
        .qwen3ASR17BGPU
    ]
}

public enum ModelRegistryError: LocalizedError {
    case downloadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .downloadFailed(let detail):
            return "Model download failed: \(detail)"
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
    private let sharedReadOnlyModelDirs: [URL]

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
        self.sharedReadOnlyModelDirs = [whisperSubModels]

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

    public func preferredGemmaSpec(for variant: GemmaContextVariant) -> SmartClipModelSpec {
        guard Self.supportsAppleCoreAIANE else { return .gemma4E2BGPU }
        switch variant {
        case .ane4k: return .gemma4E2BANE4k
        case .ane32k: return .gemma4E2BANE32k
        }
    }

    public func preferredVisionSpec() -> SmartClipModelSpec {
        Self.supportsAppleCoreAIANE ? .rfdetrNanoANE : .rfdetrNanoGPU
    }

    public func preferredASRSpec() -> SmartClipModelSpec {
        .qwen3ASR17BGPU
    }

    /// Returns an existing local file URL for `spec` if already downloaded in SmartClip's cache
    /// or in a shared local `litert-community` cache.
    public func localModelURL(for spec: SmartClipModelSpec) -> URL? {
        let minValidSize: Int64 = max(1_000_000, spec.estimatedBytes / 2)
        let primary = modelsDirURL
            .appendingPathComponent(spec.repoID, isDirectory: true)
            .appendingPathComponent(spec.fileName, isDirectory: false)
        if isValidFile(primary, minBytes: minValidSize) {
            return primary
        }
        for dir in sharedReadOnlyModelDirs {
            let candidate = dir
                .appendingPathComponent(spec.repoID, isDirectory: true)
                .appendingPathComponent(spec.fileName, isDirectory: false)
            if isValidFile(candidate, minBytes: minValidSize) {
                return candidate
            }
        }
        return nil
    }

    public func isDownloaded(_ spec: SmartClipModelSpec) -> Bool {
        localModelURL(for: spec) != nil
    }

    private func isValidFile(_ url: URL, minBytes: Int64) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber else {
            return false
        }
        return size.int64Value >= minBytes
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
        config.timeoutIntervalForResource = 3600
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
