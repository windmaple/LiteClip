import AVFoundation
import CoreGraphics
import CoreImage
import Foundation

public enum VideoInspectorError: LocalizedError {
    case invalidVideo(String)
    case audioExtractionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidVideo(let msg): return "Invalid video: \(msg)"
        case .audioExtractionFailed(let msg): return "Audio extraction failed: \(msg)"
        }
    }
}

public enum VideoInspector {
    /// Inspects video duration, resolution, frame rate, and file size.
    public static func inspect(url: URL) async throws -> VideoMetadata {
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let fileSize = (attrs?[.size] as? NSNumber)?.int64Value ?? 0

        let asset = AVURLAsset(url: url)
        do {
            let durationCM = try await asset.load(.duration)
            let tracks = try await asset.loadTracks(withMediaType: .video)
            guard let track = tracks.first else {
                throw VideoInspectorError.invalidVideo("No video track found in \(url.lastPathComponent).")
            }
            let naturalSize = try await track.load(.naturalSize)
            let transform = try await track.load(.preferredTransform)
            let transformed = naturalSize.applying(transform)
            let width = max(2, Int(abs(transformed.width).rounded()))
            let height = max(2, Int(abs(transformed.height).rounded()))
            let fps = try await track.load(.nominalFrameRate)
            let seconds = CMTimeGetSeconds(durationCM)
            guard seconds.isFinite && seconds > 0 else {
                throw VideoInspectorError.invalidVideo("Video duration is invalid.")
            }
            return VideoMetadata(
                path: url.path,
                duration: seconds,
                width: width,
                height: height,
                frameRate: fps > 0 ? fps : 30.0,
                fileSizeBytes: fileSize
            )
        } catch {
            // Fallback to ffprobe for containers AVFoundation doesn't natively parse (e.g. mkv/webm)
            if let probed = try? inspectWithFFProbe(url: url, fileSize: fileSize) {
                return probed
            }
            throw error
        }
    }

    /// Ensures a video is in an AVFoundation-playable `.mp4` container (remuxing/transcoding `.mkv`/`.webm` if needed).
    public static func ensurePlayableURL(for url: URL) async throws -> URL {
        let asset = AVURLAsset(url: url)
        if let tracks = try? await asset.loadTracks(withMediaType: .video), !tracks.isEmpty,
           let isPlayable = try? await asset.load(.isPlayable), isPlayable {
            return url
        }

        guard let ffmpegPath = findExecutable("ffmpeg") else {
            throw VideoInspectorError.invalidVideo("Unsupported container \(url.pathExtension) and ffmpeg not found.")
        }

        let cacheDir = ModelRegistry.shared.cacheDir(for: "video_previews")
        let key = "\(url.deletingPathExtension().lastPathComponent)_\(abs(url.path.hashValue)).mp4"
        let outURL = cacheDir.appendingPathComponent(key)
        if FileManager.default.fileExists(atPath: outURL.path) {
            return outURL
        }

        try runProcess(
            executable: ffmpegPath,
            arguments: [
                "-y", "-i", url.path,
                "-c:v", "h264_videotoolbox", "-b:v", "8M",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart",
                outURL.path
            ]
        )
        return outURL
    }

    /// Extracts 16 kHz mono Float32 PCM samples for the entire video (or an optional [start, end] range).
    public static func extractAudioPCM16kMono(
        from url: URL,
        start: TimeInterval? = nil,
        end: TimeInterval? = nil
    ) async throws -> [Float] {
        do {
            return try await extractAudioViaAVFoundation(from: url, start: start, end: end)
        } catch {
            return try extractAudioViaFFmpeg(from: url, start: start, end: end)
        }
    }

    private static func extractAudioViaAVFoundation(
        from url: URL,
        start: TimeInterval?,
        end: TimeInterval?
    ) async throws -> [Float] {
        let asset = AVURLAsset(url: url)
        let audioTracks = try await asset.loadTracks(withMediaType: .audio)
        guard let track = audioTracks.first else {
            throw VideoInspectorError.audioExtractionFailed("No audio track found in \(url.lastPathComponent).")
        }

        let reader = try AVAssetReader(asset: asset)
        if let s = start {
            let startTime = CMTime(seconds: max(0, s), preferredTimescale: 600)
            let duration: CMTime
            if let e = end, e > s {
                duration = CMTime(seconds: e - s, preferredTimescale: 600)
            } else {
                duration = .positiveInfinity
            }
            reader.timeRange = CMTimeRange(start: startTime, duration: duration)
        } else if let e = end {
            reader.timeRange = CMTimeRange(
                start: .zero,
                duration: CMTime(seconds: max(0.1, e), preferredTimescale: 600)
            )
        }

        let outputSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16_000,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: outputSettings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw VideoInspectorError.audioExtractionFailed("Unable to attach audio reader output.")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw VideoInspectorError.audioExtractionFailed(reader.error?.localizedDescription ?? "AVAssetReader failed to start.")
        }

        var samples: [Float] = []
        samples.reserveCapacity(16_000 * 60)

        while let sampleBuffer = output.copyNextSampleBuffer() {
            guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { continue }
            var length = 0
            var dataPointer: UnsafeMutablePointer<Int8>?
            let status = CMBlockBufferGetDataPointer(
                blockBuffer,
                atOffset: 0,
                lengthAtOffsetOut: nil,
                totalLengthOut: &length,
                dataPointerOut: &dataPointer
            )
            guard status == kCMBlockBufferNoErr, let ptr = dataPointer, length > 0 else { continue }
            let floatCount = length / MemoryLayout<Float>.size
            let floatPtr = UnsafeRawPointer(ptr).bindMemory(to: Float.self, capacity: floatCount)
            samples.append(contentsOf: UnsafeBufferPointer(start: floatPtr, count: floatCount))
        }

        if reader.status == .failed {
            throw VideoInspectorError.audioExtractionFailed(reader.error?.localizedDescription ?? "Audio read failed.")
        }
        guard !samples.isEmpty else {
            throw VideoInspectorError.audioExtractionFailed("Extracted audio track is empty.")
        }
        return samples
    }

    private static func extractAudioViaFFmpeg(
        from url: URL,
        start: TimeInterval?,
        end: TimeInterval?
    ) throws -> [Float] {
        guard let ffmpeg = findExecutable("ffmpeg") else {
            throw VideoInspectorError.audioExtractionFailed("AVFoundation failed and ffmpeg is not installed.")
        }
        let tempRaw = FileManager.default.temporaryDirectory
            .appendingPathComponent("liteclip_pcm_\(UUID().uuidString).f32")
        defer { try? FileManager.default.removeItem(at: tempRaw) }

        var args: [String] = ["-y"]
        if let s = start, s > 0 {
            args += ["-ss", String(format: "%.3f", s)]
        }
        args += ["-i", url.path]
        if let e = end {
            let dur = e - (start ?? 0)
            if dur > 0 {
                args += ["-t", String(format: "%.3f", dur)]
            }
        }
        args += ["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", tempRaw.path]
        try runProcess(executable: ffmpeg, arguments: args)

        let data = try Data(contentsOf: tempRaw)
        guard !data.isEmpty else {
            throw VideoInspectorError.audioExtractionFailed("ffmpeg produced empty PCM audio.")
        }
        let count = data.count / MemoryLayout<Float>.size
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: Float.self).prefix(count))
        }
    }

    /// Writes 16 kHz mono 16-bit PCM WAV file for LiteRT-LM audio input.
    public static func writeWAV16kMono(samples: ArraySlice<Float>, to url: URL) throws {
        let numSamples = samples.count
        let dataSize = UInt32(numSamples * 2)
        let sampleRate: UInt32 = 16_000
        let byteRate: UInt32 = sampleRate * 2
        let blockAlign: UInt16 = 2
        let bitsPerSample: UInt16 = 16
        let chunkSize: UInt32 = 36 + dataSize

        var data = Data(capacity: 44 + Int(dataSize))
        func appendLE<T: FixedWidthInteger>(_ value: T) {
            var v = value.littleEndian
            withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
        }

        data.append(contentsOf: "RIFF".utf8)
        appendLE(chunkSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        appendLE(UInt32(16))
        appendLE(UInt16(1)) // PCM
        appendLE(UInt16(1)) // mono
        appendLE(sampleRate)
        appendLE(byteRate)
        appendLE(blockAlign)
        appendLE(bitsPerSample)
        data.append(contentsOf: "data".utf8)
        appendLE(dataSize)

        for s in samples {
            let clamped = max(-1.0, min(1.0, s))
            let int16Val = Int16((clamped * 32767.0).rounded())
            appendLE(int16Val)
        }

        try data.write(to: url, options: .atomic)
    }

    /// Samples video frames evenly between [start, end] at `fps` for AI auto-reframing.
    public static func sampleFrames(
        from url: URL,
        start: TimeInterval,
        end: TimeInterval,
        fps: Double = 2.0,
        maxDimension: CGFloat = 512
    ) async throws -> [(relativeTime: TimeInterval, image: CGImage)] {
        let asset = AVURLAsset(url: url)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        generator.maximumSize = CGSize(width: maxDimension, height: maxDimension)

        let clipDur = max(0.1, end - start)
        let step = 1.0 / max(0.5, fps)
        var relativeTimes: [TimeInterval] = []
        var t: TimeInterval = 0
        while t < clipDur - 0.05 {
            relativeTimes.append(t)
            t += step
        }
        if relativeTimes.isEmpty || (clipDur - (relativeTimes.last ?? 0)) > step * 0.4 {
            relativeTimes.append(max(0, clipDur - 0.05))
        }

        var results: [(TimeInterval, CGImage)] = []
        results.reserveCapacity(relativeTimes.count)
        for rel in relativeTimes {
            try Task.checkCancellation()
            let cm = CMTime(seconds: start + rel, preferredTimescale: 600)
            do {
                let (cgImage, actualTime) = try await generator.image(at: cm)
                let actualSec = CMTimeGetSeconds(actualTime)
                let accurateRel = actualSec.isFinite ? max(0, actualSec - start) : rel
                results.append((accurateRel, cgImage))
            } catch {
                continue
            }
        }
        return results
    }

    // MARK: - Helpers

    private static func inspectWithFFProbe(url: URL, fileSize: Int64) throws -> VideoMetadata {
        guard let ffprobe = findExecutable("ffprobe") else {
            throw VideoInspectorError.invalidVideo("ffprobe not found.")
        }
        let output = try runProcessOutput(
            executable: ffprobe,
            arguments: [
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height,r_frame_rate:format=duration",
                "-of", "json",
                url.path
            ]
        )
        guard let json = try JSONSerialization.jsonObject(with: output) as? [String: Any],
              let streams = json["streams"] as? [[String: Any]],
              let first = streams.first,
              let format = json["format"] as? [String: Any],
              let durStr = format["duration"] as? String,
              let duration = Double(durStr) else {
            throw VideoInspectorError.invalidVideo("Could not parse ffprobe metadata.")
        }
        let width = (first["width"] as? Int) ?? 1920
        let height = (first["height"] as? Int) ?? 1080
        var fps: Float = 30
        if let rateStr = first["r_frame_rate"] as? String {
            let parts = rateStr.split(separator: "/").compactMap { Double($0) }
            if parts.count == 2, parts[1] > 0 {
                fps = Float(parts[0] / parts[1])
            }
        }
        return VideoMetadata(
            path: url.path,
            duration: duration,
            width: width,
            height: height,
            frameRate: fps,
            fileSizeBytes: fileSize
        )
    }

    public static func findExecutable(_ name: String) -> String? {
        let candidates = [
            "/opt/homebrew/bin/\(name)",
            "/usr/local/bin/\(name)",
            "/usr/bin/\(name)"
        ]
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    private static func runProcess(executable: String, arguments: [String]) throws {
        _ = try runProcessOutput(executable: executable, arguments: arguments)
    }

    private static func runProcessOutput(executable: String, arguments: [String]) throws -> Data {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = arguments
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        guard proc.terminationStatus == 0 else {
            let msg = String(data: errData, encoding: .utf8) ?? "exit code \(proc.terminationStatus)"
            throw VideoInspectorError.audioExtractionFailed(msg)
        }
        return outData
    }
}
