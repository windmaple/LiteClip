import AppKit
import AVFoundation
import Foundation
import SmartClipCore
import SwiftUI

@MainActor
public final class SmartClipViewModel: ObservableObject {
    // Source Video
    @Published public var sourceVideoURL: URL?
    @Published public var playableVideoURL: URL?
    @Published public var videoMetadata: VideoMetadata?

    // Configuration
    @Published public var config: PipelineConfig = PipelineConfig()
    @Published public var outputDirectory: URL = ModelRegistry.shared.exportsDirURL

    // Pipeline State
    @Published public var isRunning: Bool = false
    @Published public var progress: PipelineProgress = PipelineProgress(stage: .idle, fraction: 0, message: "Drop a video to begin")
    @Published public var errorMessage: String?

    // Results
    @Published public var transcript: TranscriptResult?
    @Published public var clips: [ViralClipCandidate] = []
    @Published public var selectedClipID: UUID?
    @Published public var lastGemmaBackend: HardwareBackend = ModelRegistry.supportsAppleCoreAIANE ? .ane : .gpu
    @Published public var lastVisionBackend: HardwareBackend = ModelRegistry.supportsAppleCoreAIANE ? .ane : .gpu
    @Published public var lastTotalElapsedSeconds: Double?

    // Single-clip re-export state
    @Published public var isExportingSingle: Bool = false
    @Published public var singleExportProgress: Double = 0
    @Published public var singleExportMessage: String = ""

    // Model Cache Status
    @Published public var cachedModelIDs: Set<String> = []
    @Published public var modelCacheLocations: [String: ModelCacheLocation] = [:]
    @Published public var totalOwnedStorageBytes: Int64 = 0
    @Published public var isDownloadingModels: Bool = false
    @Published public var modelDownloadMessage: String = ""
    @Published public var modelDownloadProgress: Double = 0
    @Published public var modelStatusBanner: String?
    @Published public var showSettingsSheet: Bool = false

    private let pipeline = SmartClipPipeline()
    private var activeTask: Task<Void, Never>?

    public init() {
        refreshModelCacheStatus()
    }

    public var selectedClip: ViralClipCandidate? {
        guard let id = selectedClipID else { return clips.first }
        return clips.first(where: { $0.id == id }) ?? clips.first
    }

    public var selectedClipIndex: Int? {
        guard let clip = selectedClip else { return nil }
        return clips.firstIndex(where: { $0.id == clip.id })
    }

    public func refreshModelCacheStatus() {
        var found: Set<String> = []
        var locations: [String: ModelCacheLocation] = [:]
        for spec in SmartClipModelSpec.allSpecs {
            let loc = ModelRegistry.shared.cacheLocation(for: spec)
            locations[spec.id] = loc
            if loc.isAvailable {
                found.insert(spec.id)
            }
        }
        cachedModelIDs = found
        modelCacheLocations = locations
        totalOwnedStorageBytes = ModelRegistry.shared.totalOwnedStorageBytes()
    }

    // MARK: - Video Selection

    public func openVideoPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.movie, .mpeg4Movie, .quickTimeMovie]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.title = "Choose a Long Video for SmartClip"
        if panel.runModal() == .OK, let url = panel.url {
            loadVideo(url: url, autoStart: true)
        }
    }

    public func loadVideo(url: URL, autoStart: Bool = true) {
        cancelPipeline()
        errorMessage = nil
        sourceVideoURL = url
        playableVideoURL = nil
        videoMetadata = nil
        transcript = nil
        clips = []
        selectedClipID = nil
        lastTotalElapsedSeconds = nil

        let baseName = url.deletingPathExtension().lastPathComponent
        let timestamp = Self.folderDateStamp()
        outputDirectory = ModelRegistry.shared.exportsDirURL
            .appendingPathComponent("\(baseName)_\(timestamp)", isDirectory: true)

        Task {
            do {
                let meta = try await VideoInspector.inspect(url: url)
                let playable = try await VideoInspector.ensurePlayableURL(for: url)
                self.videoMetadata = meta
                self.playableVideoURL = playable
                if autoStart {
                    self.startFullPipeline()
                }
            } catch {
                self.errorMessage = error.localizedDescription
            }
        }
    }

    public func resetProject() {
        cancelPipeline()
        sourceVideoURL = nil
        playableVideoURL = nil
        videoMetadata = nil
        transcript = nil
        clips = []
        selectedClipID = nil
        errorMessage = nil
        progress = PipelineProgress(stage: .idle, fraction: 0, message: "Drop a video to begin")
    }

    // MARK: - Full SmartClip Pipeline

    public func startFullPipeline() {
        guard let videoURL = sourceVideoURL else { return }
        cancelPipeline()
        isRunning = true
        errorMessage = nil
        clips = []
        selectedClipID = nil
        progress = PipelineProgress(stage: .preparingModels, fraction: 0.01, message: "Starting on-device LiteRT pipeline...")

        let currentConfig = config
        let outDir = outputDirectory

        activeTask = Task { [weak self] in
            guard let self else { return }
            do {
                let result = try await self.pipeline.runFullPipeline(
                    videoURL: videoURL,
                    outputDirectory: outDir,
                    config: currentConfig
                ) { [weak self] update in
                    Task { @MainActor in
                        self?.progress = update
                    }
                }
                guard !Task.isCancelled else { return }
                self.videoMetadata = result.metadata
                self.transcript = result.transcript
                self.clips = result.clips
                self.selectedClipID = result.clips.first?.id
                self.lastGemmaBackend = result.gemmaBackend
                if let vb = result.visionBackend {
                    self.lastVisionBackend = vb
                }
                self.lastTotalElapsedSeconds = result.totalElapsedSeconds
                self.isRunning = false
                self.refreshModelCacheStatus()
            } catch {
                guard !Task.isCancelled else {
                    self.isRunning = false
                    return
                }
                self.isRunning = false
                self.errorMessage = error.localizedDescription
                self.progress = PipelineProgress(stage: .failed, fraction: 0, message: error.localizedDescription)
            }
        }
    }

    public func cancelPipeline() {
        activeTask?.cancel()
        activeTask = nil
        isRunning = false
    }

    // MARK: - Clip Editing & Re-Export

    public func adjustSelectedClip(startDelta: TimeInterval = 0, endDelta: TimeInterval = 0) {
        guard let idx = selectedClipIndex, let meta = videoMetadata else { return }
        var clip = clips[idx]
        let newStart = max(0, min(clip.endTime - 3.0, clip.startTime + startDelta))
        let newEnd = max(newStart + 3.0, min(meta.duration, clip.endTime + endDelta))
        clip.startTime = newStart
        clip.endTime = newEnd
        if let tr = transcript {
            clip.segments = Gemma4ClipAnalyzer.extractSegmentsForClip(
                allSegments: tr.segments,
                startTime: newStart,
                endTime: newEnd
            )
        }
        clip.cropTrack = nil // re-track on next export if bounds changed
        clip.exportedVideoPath = nil
        clips[idx] = clip
    }

    public func updateSegmentText(segmentID: Int, newText: String) {
        guard let idx = selectedClipIndex else { return }
        var clip = clips[idx]
        guard let sIdx = clip.segments.firstIndex(where: { $0.id == segmentID }) else { return }
        var seg = clip.segments[sIdx]
        seg.text = newText
        seg.words = SRTFormatter.synthesizeWordTimings(
            text: newText,
            startTime: seg.startTime,
            endTime: seg.endTime
        )
        clip.segments[sIdx] = seg
        clip.exportedVideoPath = nil
        clips[idx] = clip
    }

    public func reExportSelectedClip() {
        guard let videoURL = sourceVideoURL, let idx = selectedClipIndex else { return }
        let clip = clips[idx]
        let style = config.subtitleStyle
        let aspect = config.aspectRatio
        let reframe = config.enableAutoReframe
        let outDir = outputDirectory

        isExportingSingle = true
        singleExportProgress = 0.02
        singleExportMessage = "Rendering \(clip.title)..."
        errorMessage = nil

        Task {
            do {
                let updated = try await pipeline.exportSingleClip(
                    videoURL: videoURL,
                    clip: clip,
                    outputDirectory: outDir,
                    style: style,
                    aspectRatio: aspect,
                    reframeIfMissing: reframe
                ) { [weak self] frac, msg in
                    Task { @MainActor in
                        self?.singleExportProgress = frac
                        self?.singleExportMessage = msg
                    }
                }
                if let currentIdx = self.clips.firstIndex(where: { $0.id == updated.id }) {
                    self.clips[currentIdx] = updated
                }
                self.isExportingSingle = false
                self.singleExportProgress = 1.0
                self.singleExportMessage = "Export ready"
            } catch {
                self.isExportingSingle = false
                self.errorMessage = error.localizedDescription
            }
        }
    }

    public func revealFileInFinder(_ path: String?) {
        guard let path else { return }
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }

    public func openOutputFolder() {
        try? FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        NSWorkspace.shared.open(outputDirectory)
    }

    // MARK: - Model Pre-Download & Removal

    public func downloadModel(_ spec: SmartClipModelSpec) {
        guard !isDownloadingModels else { return }
        isDownloadingModels = true
        modelStatusBanner = nil
        modelDownloadProgress = 0
        modelDownloadMessage = "Preparing \(spec.displayName)..."

        Task {
            do {
                if spec.preferredBackend == .ane && ModelRegistry.supportsAppleCoreAIANE {
                    _ = try await LiteRTDispatchManager.shared.ensureAppleCoreAIDispatchDirectory { msg in
                        Task { @MainActor in self.modelDownloadMessage = msg }
                    }
                }
                _ = try await ModelRegistry.shared.ensureModel(spec) { frac, msg in
                    Task { @MainActor in
                        self.modelDownloadProgress = frac
                        self.modelDownloadMessage = msg
                    }
                }
                self.refreshModelCacheStatus()
                self.isDownloadingModels = false
                self.modelDownloadMessage = "\(spec.displayName) ready"
                self.modelStatusBanner = "Downloaded \(spec.displayName)"
            } catch {
                self.isDownloadingModels = false
                self.errorMessage = error.localizedDescription
            }
        }
    }

    public func removeModel(_ spec: SmartClipModelSpec) {
        guard !isRunning && !isDownloadingModels else { return }
        pipeline.unloadAllModels()
        do {
            let freed = try ModelRegistry.shared.removeModel(spec)
            refreshModelCacheStatus()
            let sizeStr = ByteCountFormatter.string(fromByteCount: freed, countStyle: .file)
            modelStatusBanner = "Removed \(spec.displayName) (freed \(sizeStr))"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func clearCompiledCache(for spec: SmartClipModelSpec) {
        guard !isRunning else { return }
        pipeline.unloadAllModels()
        let freed = ModelRegistry.shared.clearCompiledCache(for: spec.id)
        refreshModelCacheStatus()
        let sizeStr = ByteCountFormatter.string(fromByteCount: freed, countStyle: .file)
        modelStatusBanner = "Cleared compiled cache for \(spec.displayName) (freed \(sizeStr))"
    }

    public func removeAllOwnedModels() {
        guard !isRunning && !isDownloadingModels else { return }
        pipeline.unloadAllModels()
        do {
            let freed = try ModelRegistry.shared.removeAllOwnedModels()
            refreshModelCacheStatus()
            let sizeStr = ByteCountFormatter.string(fromByteCount: freed, countStyle: .file)
            modelStatusBanner = "Removed all SmartClip-owned models & caches (freed \(sizeStr))"
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    public func openModelsFolder() {
        NSWorkspace.shared.open(ModelRegistry.shared.modelsDirURL)
    }

    private static func folderDateStamp() -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        return f.string(from: Date())
    }
}
