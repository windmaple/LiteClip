import AVFoundation
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation

public enum ShortVideoExporterError: LocalizedError {
    case missingVideoTrack
    case writerSetupFailed(String)
    case exportFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingVideoTrack: return "Source video has no readable video track."
        case .writerSetupFailed(let msg): return "Video export setup failed: \(msg)"
        case .exportFailed(let msg): return "Short video export failed: \(msg)"
        }
    }
}

/// Hardware-accelerated 9:16 (or custom aspect) short video renderer using
/// `AVAssetReader` + `AVAssetWriter` (VideoToolbox H.264 + AAC) + `CoreImage` GPU compositing.
/// Applies smooth per-frame active-speaker crop tracking and dynamic word-by-word subtitles.
public enum ShortVideoExporter {
    public static func exportShort(
        sourceVideoURL: URL,
        clip: ViralClipCandidate,
        outputVideoURL: URL,
        outputSRTURL: URL? = nil,
        style: SubtitleStyle = .viralPop,
        aspectRatio: AspectRatioPreset = .vertical9x16,
        progress: (@Sendable (Double, String) -> Void)? = nil
    ) async throws {
        // Ensure output parent directory exists and remove any stale output file
        let outDir = outputVideoURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: outputVideoURL.path) {
            try FileManager.default.removeItem(at: outputVideoURL)
        }

        // Write companion SRT file if requested
        if let srtURL = outputSRTURL {
            let srtText = SRTFormatter.exportSRT(segments: clip.segments, timeOffset: 0)
            try srtText.write(to: srtURL, atomically: true, encoding: .utf8)
        }

        let playableURL = try await VideoInspector.ensurePlayableURL(for: sourceVideoURL)
        let asset = AVURLAsset(url: playableURL)

        let videoTracks = try await asset.loadTracks(withMediaType: .video)
        guard let videoTrack = videoTracks.first else {
            throw ShortVideoExporterError.missingVideoTrack
        }
        let audioTracks = (try? await asset.loadTracks(withMediaType: .audio)) ?? []

        let naturalSize = try await videoTrack.load(.naturalSize)
        let preferredTransform = try await videoTrack.load(.preferredTransform)
        let nominalFPS = try await videoTrack.load(.nominalFrameRate)
        let transformedBounds = CGRect(origin: .zero, size: naturalSize).applying(preferredTransform)
        let orientedSourceSize = CGSize(width: abs(transformedBounds.width), height: abs(transformedBounds.height))

        let outputSize = aspectRatio.outputSize(for: orientedSourceSize)
        let outWidth = max(2, Int(outputSize.width.rounded()) & ~1)
        let outHeight = max(2, Int(outputSize.height.rounded()) & ~1)
        let finalRenderSize = CGSize(width: outWidth, height: outHeight)

        let clipStart = max(0, clip.startTime)
        let clipDuration = max(0.5, clip.endTime - clipStart)
        let timeRange = CMTimeRange(
            start: CMTime(seconds: clipStart, preferredTimescale: 600),
            duration: CMTime(seconds: clipDuration, preferredTimescale: 600)
        )

        // Setup reader
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = timeRange

        let videoReaderSettings: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        let videoOutput = AVAssetReaderTrackOutput(track: videoTrack, outputSettings: videoReaderSettings)
        videoOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(videoOutput) else {
            throw ShortVideoExporterError.writerSetupFailed("Cannot attach video reader output.")
        }
        reader.add(videoOutput)

        var audioOutput: AVAssetReaderTrackOutput?
        if let audioTrack = audioTracks.first {
            let audioReaderSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: 48_000,
                AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 16,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsFloatKey: false,
                AVLinearPCMIsNonInterleaved: false
            ]
            let aOut = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: audioReaderSettings)
            aOut.alwaysCopiesSampleData = false
            if reader.canAdd(aOut) {
                reader.add(aOut)
                audioOutput = aOut
            }
        }

        // Setup writer (H.264 hardware VideoToolbox + AAC)
        let writer = try AVAssetWriter(outputURL: outputVideoURL, fileType: .mp4)
        writer.shouldOptimizeForNetworkUse = true

        let targetBitrate = max(4_500_000, min(14_000_000, outWidth * outHeight * 5))
        let videoWriterSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: outWidth,
            AVVideoHeightKey: outHeight,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: targetBitrate,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                AVVideoExpectedSourceFrameRateKey: nominalFPS > 0 ? Int(nominalFPS.rounded()) : 30
            ]
        ]
        let videoInput = AVAssetWriterInput(mediaType: .video, outputSettings: videoWriterSettings)
        videoInput.expectsMediaDataInRealTime = false

        let pixelBufferAttrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: outWidth,
            kCVPixelBufferHeightKey as String: outHeight,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        let pixelAdaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: videoInput,
            sourcePixelBufferAttributes: pixelBufferAttrs
        )
        guard writer.canAdd(videoInput) else {
            throw ShortVideoExporterError.writerSetupFailed("Cannot attach H.264 writer input.")
        }
        writer.add(videoInput)

        var audioInput: AVAssetWriterInput?
        if audioOutput != nil {
            let audioWriterSettings: [String: Any] = [
                AVFormatIDKey: kAudioFormatMPEG4AAC,
                AVSampleRateKey: 48_000,
                AVNumberOfChannelsKey: 2,
                AVEncoderBitRateKey: 192_000
            ]
            let aIn = AVAssetWriterInput(mediaType: .audio, outputSettings: audioWriterSettings)
            aIn.expectsMediaDataInRealTime = false
            if writer.canAdd(aIn) {
                writer.add(aIn)
                audioInput = aIn
            }
        }

        guard reader.startReading() else {
            throw ShortVideoExporterError.exportFailed(reader.error?.localizedDescription ?? "AVAssetReader failed to start.")
        }
        guard writer.startWriting() else {
            throw ShortVideoExporterError.exportFailed(writer.error?.localizedDescription ?? "AVAssetWriter failed to start.")
        }
        writer.startSession(atSourceTime: .zero)

        let subtitleRenderer = DynamicSubtitleRenderer(
            segments: clip.segments,
            highlightKeywords: clip.highlightKeywords,
            style: style,
            renderSize: finalRenderSize
        )
        let cropTrack = clip.cropTrack
        let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
        let ciOrientationTransform = Self.coreImageOrientationTransform(for: preferredTransform)

        progress?(0.02, "Rendering \(outWidth)x\(outHeight) short with \(style.displayName) subtitles...")

        // Each AVFoundation object below is exclusively driven by its own dedicated serial DispatchQueue.
        nonisolated(unsafe) let uReader = reader
        nonisolated(unsafe) let uWriter = writer
        nonisolated(unsafe) let uVideoOutput = videoOutput
        nonisolated(unsafe) let uVideoInput = videoInput
        nonisolated(unsafe) let uPixelAdaptor = pixelAdaptor
        nonisolated(unsafe) let uAudioOutput = audioOutput
        nonisolated(unsafe) let uAudioInput = audioInput

        try await withCheckedThrowingContinuation { (cont: CheckedContinuation<Void, Error>) in
            let videoQueue = DispatchQueue(label: "liteclip.export.video", qos: .userInitiated)
            let audioQueue = DispatchQueue(label: "liteclip.export.audio", qos: .userInitiated)
            let group = DispatchGroup()
            let errLock = NSLock()
            var capturedError: Error?

            func recordError(_ err: Error) {
                errLock.withLock {
                    if capturedError == nil { capturedError = err }
                }
            }

            // Video pump (uses shared timeRange.start origin so video, audio, and cropTrack stay frame-locked)
            group.enter()
            var lastProgressReport = CFAbsoluteTimeGetCurrent()
            let sharedOrigin = timeRange.start

            uVideoInput.requestMediaDataWhenReady(on: videoQueue) {
                while uVideoInput.isReadyForMoreMediaData {
                    if Task.isCancelled {
                        uReader.cancelReading()
                        uVideoInput.markAsFinished()
                        group.leave()
                        return
                    }
                    guard let sample = uVideoOutput.copyNextSampleBuffer() else {
                        uVideoInput.markAsFinished()
                        group.leave()
                        return
                    }
                    guard let srcBuffer = CMSampleBufferGetImageBuffer(sample) else { continue }
                    let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                    let relCM = CMTimeSubtract(pts, sharedOrigin)
                    let relSec = max(0, CMTimeGetSeconds(relCM))

                    autoreleasepool {
                        var image = CIImage(cvPixelBuffer: srcBuffer)
                        if !ciOrientationTransform.isIdentity {
                            image = image.transformed(by: ciOrientationTransform)
                        }
                        // Normalize origin to (0,0)
                        let ext = image.extent
                        if ext.origin != .zero {
                            image = image.transformed(by: CGAffineTransform(translationX: -ext.origin.x, y: -ext.origin.y))
                        }

                        // Compute dynamic active-speaker crop rect in source coordinates
                        let centerX = cropTrack?.centerX(atRelativeTime: relSec) ?? 0.5
                        let framed = Self.cropAndScale(
                            image: image,
                            targetSize: finalRenderSize,
                            focusCenterX: centerX
                        )

                        // Composite dynamic word-by-word subtitles
                        let finalImage: CIImage
                        if let subtitleOverlay = subtitleRenderer.overlayImage(at: relSec) {
                            finalImage = subtitleOverlay.composited(over: framed)
                        } else {
                            finalImage = framed
                        }

                        guard let pool = uPixelAdaptor.pixelBufferPool else { return }
                        var dstPixelBuffer: CVPixelBuffer?
                        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &dstPixelBuffer)
                        guard status == kCVReturnSuccess, let dstBuffer = dstPixelBuffer else { return }

                        ciContext.render(
                            finalImage,
                            to: dstBuffer,
                            bounds: CGRect(origin: .zero, size: finalRenderSize),
                            colorSpace: CGColorSpaceCreateDeviceRGB()
                        )

                        let clampedPTS = CMTimeCompare(relCM, .zero) < 0 ? .zero : relCM
                        if !uPixelAdaptor.append(dstBuffer, withPresentationTime: clampedPTS) {
                            if let wErr = uWriter.error {
                                recordError(wErr)
                            }
                        }
                    }

                    let now = CFAbsoluteTimeGetCurrent()
                    if now - lastProgressReport >= 0.2 {
                        lastProgressReport = now
                        let frac = max(0.02, min(0.96, relSec / max(0.1, clipDuration)))
                        progress?(frac, String(format: "Rendering short (%.0f%%)...", frac * 100.0))
                    }
                }
            }

            // Audio pump (uses same sharedOrigin as video + gentle 25ms fade-in / 60ms fade-out)
            if uAudioOutput != nil, uAudioInput != nil {
                group.enter()
                uAudioInput?.requestMediaDataWhenReady(on: audioQueue) {
                    guard let aOut = uAudioOutput, let aIn = uAudioInput else {
                        group.leave()
                        return
                    }
                    while aIn.isReadyForMoreMediaData {
                        if Task.isCancelled {
                            aIn.markAsFinished()
                            group.leave()
                            return
                        }
                        guard let sample = aOut.copyNextSampleBuffer() else {
                            aIn.markAsFinished()
                            group.leave()
                            return
                        }
                        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
                        let relStartSec = max(0, CMTimeGetSeconds(CMTimeSubtract(pts, sharedOrigin)))
                        Self.applyEdgeFadesToPCM16(
                            sample: sample,
                            bufferStartSec: relStartSec,
                            clipDuration: clipDuration,
                            fadeInSec: 0.025,
                            fadeOutSec: 0.060
                        )
                        if let shifted = Self.shiftSampleBuffer(sample, bySubtracting: sharedOrigin) {
                            _ = aIn.append(shifted)
                        }
                    }
                }
            }

            group.notify(queue: DispatchQueue.global(qos: .userInitiated)) {
                let err = errLock.withLock { capturedError }

                if let err {
                    uWriter.cancelWriting()
                    cont.resume(throwing: err)
                    return
                }
                if uReader.status == .failed {
                    uWriter.cancelWriting()
                    cont.resume(throwing: uReader.error ?? ShortVideoExporterError.exportFailed("Reader failed."))
                    return
                }
                uWriter.finishWriting {
                    if uWriter.status == .completed {
                        progress?(1.0, "Exported \(outputVideoURL.lastPathComponent)")
                        cont.resume(returning: ())
                    } else {
                        cont.resume(throwing: uWriter.error ?? ShortVideoExporterError.exportFailed("Writer finished with status \(uWriter.status.rawValue)."))
                    }
                }
            }
        }
    }

    /// Crops `image` around `focusCenterX` (normalized 0..1) to match `targetSize`'s aspect ratio
    /// and scales cleanly to `targetSize`.
    public static func cropAndScale(
        image: CIImage,
        targetSize: CGSize,
        focusCenterX: Double
    ) -> CIImage {
        let srcRect = image.extent
        guard srcRect.width > 1 && srcRect.height > 1 else { return image }

        let targetAspect = targetSize.width / targetSize.height
        let srcAspect = srcRect.width / srcRect.height

        let cropRect: CGRect
        if srcAspect > targetAspect {
            // Source is wider than target (e.g. 16:9 -> 9:16): pan horizontally to track speaker
            let cropW = srcRect.height * targetAspect
            let rawX = srcRect.minX + CGFloat(focusCenterX) * srcRect.width - cropW * 0.5
            let clampedX = max(srcRect.minX, min(srcRect.maxX - cropW, rawX))
            cropRect = CGRect(x: clampedX, y: srcRect.minY, width: cropW, height: srcRect.height)
        } else {
            // Source is taller or equal: center-crop vertically
            let cropH = srcRect.width / targetAspect
            let clampedY = srcRect.minY + (srcRect.height - cropH) * 0.5
            cropRect = CGRect(x: srcRect.minX, y: max(srcRect.minY, clampedY), width: srcRect.width, height: min(srcRect.height, cropH))
        }

        let cropped = image
            .cropped(to: cropRect)
            .transformed(by: CGAffineTransform(translationX: -cropRect.minX, y: -cropRect.minY))

        let scaleX = targetSize.width / max(1, cropRect.width)
        let scaleY = targetSize.height / max(1, cropRect.height)
        return cropped
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            .cropped(to: CGRect(origin: .zero, size: targetSize))
    }

    /// Converts AVAssetTrack's UIKit/top-left preferredTransform to CoreImage bottom-left orientation.
    private static func coreImageOrientationTransform(for t: CGAffineTransform) -> CGAffineTransform {
        // Common video rotations: 0, 90, 180, 270
        let angle = atan2(t.b, t.a)
        let degrees = Int((angle * 180.0 / .pi).rounded())
        switch (degrees + 360) % 360 {
        case 90:
            return CGAffineTransform(rotationAngle: -.pi / 2)
        case 180:
            return CGAffineTransform(rotationAngle: .pi)
        case 270:
            return CGAffineTransform(rotationAngle: .pi / 2)
        default:
            return .identity
        }
    }

    private static func applyEdgeFadesToPCM16(
        sample: CMSampleBuffer,
        bufferStartSec: TimeInterval,
        clipDuration: TimeInterval,
        fadeInSec: TimeInterval,
        fadeOutSec: TimeInterval
    ) {
        let fadeOutStart = max(fadeInSec, clipDuration - fadeOutSec)
        guard bufferStartSec < fadeInSec + 0.05 || bufferStartSec + 0.15 > fadeOutStart else { return }
        guard let block = CMSampleBufferGetDataBuffer(sample) else { return }
        var totalLen = 0
        var ptr: UnsafeMutablePointer<Int8>?
        guard CMBlockBufferGetDataPointer(block, atOffset: 0, lengthAtOffsetOut: nil, totalLengthOut: &totalLen, dataPointerOut: &ptr) == kCMBlockBufferNoErr,
              let ptr, totalLen >= 4 else { return }

        let numFrames = totalLen / 4 // 2 channels * 2 bytes (Int16 stereo @ 48 kHz)
        let samples = UnsafeMutableRawPointer(ptr).bindMemory(to: Int16.self, capacity: numFrames * 2)
        let invSR = 1.0 / 48_000.0
        for f in 0..<numFrames {
            let t = bufferStartSec + Double(f) * invSR
            var gain = 1.0
            if t < fadeInSec {
                gain = min(gain, max(0.0, t / max(1e-4, fadeInSec)))
            }
            if t > fadeOutStart {
                gain = min(gain, max(0.0, (clipDuration - t) / max(1e-4, fadeOutSec)))
            }
            if gain < 0.999 {
                let idx = f * 2
                samples[idx] = Int16((Double(samples[idx]) * gain).rounded())
                samples[idx + 1] = Int16((Double(samples[idx + 1]) * gain).rounded())
            }
        }
    }

    private static func shiftSampleBuffer(_ sample: CMSampleBuffer, bySubtracting offset: CMTime) -> CMSampleBuffer? {
        var count: CMItemCount = 0
        CMSampleBufferGetSampleTimingInfoArray(sample, entryCount: 0, arrayToFill: nil, entriesNeededOut: &count)
        guard count > 0 else { return sample }

        var timing = [CMSampleTimingInfo](repeating: CMSampleTimingInfo(), count: count)
        CMSampleBufferGetSampleTimingInfoArray(sample, entryCount: count, arrayToFill: &timing, entriesNeededOut: &count)
        for i in 0..<count {
            if timing[i].presentationTimeStamp.isValid {
                let shifted = CMTimeSubtract(timing[i].presentationTimeStamp, offset)
                timing[i].presentationTimeStamp = CMTimeCompare(shifted, .zero) < 0 ? .zero : shifted
            }
            if timing[i].decodeTimeStamp.isValid {
                let shifted = CMTimeSubtract(timing[i].decodeTimeStamp, offset)
                timing[i].decodeTimeStamp = CMTimeCompare(shifted, .zero) < 0 ? .zero : shifted
            }
        }
        var copy: CMSampleBuffer?
        let status = CMSampleBufferCreateCopyWithNewTiming(
            allocator: kCFAllocatorDefault,
            sampleBuffer: sample,
            sampleTimingEntryCount: count,
            sampleTimingArray: &timing,
            sampleBufferOut: &copy
        )
        return status == noErr ? copy : nil
    }
}
