import Compression
import CryptoKit
import Foundation

public enum LiteRTDispatchError: LocalizedError {
    case downloadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .downloadFailed(let detail):
            return "Apple Core AI dispatch library error: \(detail)"
        }
    }
}

/// Manages `libLiteRtDispatch_AppleCoreAI.dylib`, required for LiteRT / LiteRT-LM
/// execution on the Apple Neural Engine (ANE) on macOS 27+.
public final class LiteRTDispatchManager: @unchecked Sendable {
    public static let shared = LiteRTDispatchManager()

    private static let archiveURL = URL(
        string: "https://storage.googleapis.com/litert/binaries/nightly/archive/litert_prebuilts_20261216.zip"
    )!
    private static let archiveEntry = "macos_arm64/libLiteRtDispatch_AppleCoreAI.dylib"
    private static let dylibName = "libLiteRtDispatch_AppleCoreAI.dylib"
    private static let expectedSHA256 = "9313a62d3a02a03ff3e240e894561b69aea99508d0ad8b514a914ebe1c728101"

    public func ensureAppleCoreAIDispatchDirectory(
        progress: (@Sendable (String) -> Void)? = nil
    ) async throws -> URL {
        let dispatchDir = ModelRegistry.shared.dispatchDirURL
        try FileManager.default.createDirectory(at: dispatchDir, withIntermediateDirectories: true)
        let dylibURL = dispatchDir.appendingPathComponent(Self.dylibName, isDirectory: false)

        if let data = try? Data(contentsOf: dylibURL), Self.sha256Hex(data) == Self.expectedSHA256 {
            return dispatchDir
        }

        // Reuse verified local copy if already installed in a sibling app cache
        if let appSupport = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first {
            for siblingApp in ["WhisperSub", "SmartClip"] {
                let siblingURL = appSupport
                    .appendingPathComponent("\(siblingApp)/litert_dispatch/\(Self.dylibName)")
                if let data = try? Data(contentsOf: siblingURL), Self.sha256Hex(data) == Self.expectedSHA256 {
                    try data.write(to: dylibURL, options: .atomic)
                    try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: dylibURL.path)
                    return dispatchDir
                }
            }
        }

        progress?("Fetching Apple Core AI ANE dispatch library (~1 MB)...")
        let extractedData = try await Self.fetchSingleZipEntryOverHTTPRange(
            archiveURL: Self.archiveURL,
            entryName: Self.archiveEntry
        )
        let actualSHA = Self.sha256Hex(extractedData)
        guard actualSHA == Self.expectedSHA256 else {
            throw LiteRTDispatchError.downloadFailed("Checksum mismatch (got \(actualSHA)).")
        }

        try extractedData.write(to: dylibURL, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: dylibURL.path)
        return dispatchDir
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func fetchSingleZipEntryOverHTTPRange(
        archiveURL: URL,
        entryName: String
    ) async throws -> Data {
        func fetchRange(_ start: Int64, _ endInclusive: Int64) async throws -> (Data, HTTPURLResponse) {
            var req = URLRequest(url: archiveURL)
            req.setValue("bytes=\(start)-\(endInclusive)", forHTTPHeaderField: "Range")
            req.timeoutInterval = 60
            let (data, resp) = try await URLSession.shared.data(for: req)
            guard let http = resp as? HTTPURLResponse, http.statusCode == 206 else {
                throw LiteRTDispatchError.downloadFailed("Server did not return HTTP 206 for Range request.")
            }
            return (data, http)
        }

        let (_, probeResp) = try await fetchRange(0, 0)
        guard let contentRange = probeResp.value(forHTTPHeaderField: "Content-Range"),
              let totalStr = contentRange.split(separator: "/").last,
              let totalSize = Int64(totalStr),
              totalSize > 22 else {
            throw LiteRTDispatchError.downloadFailed("Could not determine remote archive size.")
        }

        let tailSize = min(totalSize, Int64(65536))
        let tailStart = totalSize - tailSize
        let (tailData, _) = try await fetchRange(tailStart, totalSize - 1)
        let bytes = [UInt8](tailData)

        var eocdOffset: Int?
        if bytes.count >= 22 {
            for idx in stride(from: bytes.count - 22, through: 0, by: -1) {
                if bytes[idx] == 0x50 && bytes[idx + 1] == 0x4b && bytes[idx + 2] == 0x05 && bytes[idx + 3] == 0x06 {
                    eocdOffset = idx
                    break
                }
            }
        }
        guard let eocd = eocdOffset else {
            throw LiteRTDispatchError.downloadFailed("Invalid ZIP EOCD header.")
        }

        func readUInt16(_ arr: [UInt8], _ offset: Int) -> UInt16 {
            UInt16(arr[offset]) | (UInt16(arr[offset + 1]) << 8)
        }
        func readUInt32(_ arr: [UInt8], _ offset: Int) -> UInt32 {
            UInt32(arr[offset])
                | (UInt32(arr[offset + 1]) << 8)
                | (UInt32(arr[offset + 2]) << 16)
                | (UInt32(arr[offset + 3]) << 24)
        }

        let cdSize = Int64(readUInt32(bytes, eocd + 12))
        let cdOffset = Int64(readUInt32(bytes, eocd + 16))
        guard cdSize > 0, cdOffset >= 0, cdOffset + cdSize <= totalSize else {
            throw LiteRTDispatchError.downloadFailed("Invalid ZIP central directory bounds.")
        }

        let cdBytes: [UInt8]
        if cdOffset >= tailStart {
            let localStart = Int(cdOffset - tailStart)
            cdBytes = Array(bytes[localStart..<(localStart + Int(cdSize))])
        } else {
            let (cdData, _) = try await fetchRange(cdOffset, cdOffset + cdSize - 1)
            cdBytes = [UInt8](cdData)
        }

        var cursor = 0
        var foundMethod: UInt16?
        var foundCompSize: Int64 = 0
        var foundUncompSize = 0
        var foundLocalOffset: Int64 = 0

        while cursor + 46 <= cdBytes.count {
            guard cdBytes[cursor] == 0x50 && cdBytes[cursor + 1] == 0x4b
                    && cdBytes[cursor + 2] == 0x01 && cdBytes[cursor + 3] == 0x02 else {
                break
            }
            let method = readUInt16(cdBytes, cursor + 10)
            let compSize = Int64(readUInt32(cdBytes, cursor + 20))
            let uncompSize = Int(readUInt32(cdBytes, cursor + 24))
            let nameLen = Int(readUInt16(cdBytes, cursor + 28))
            let extraLen = Int(readUInt16(cdBytes, cursor + 30))
            let commentLen = Int(readUInt16(cdBytes, cursor + 32))
            let localOffset = Int64(readUInt32(cdBytes, cursor + 42))

            let nameStart = cursor + 46
            guard nameStart + nameLen <= cdBytes.count else { break }
            let name = String(bytes: cdBytes[nameStart..<(nameStart + nameLen)], encoding: .utf8)
            if name == entryName {
                foundMethod = method
                foundCompSize = compSize
                foundUncompSize = uncompSize
                foundLocalOffset = localOffset
                break
            }
            cursor = nameStart + nameLen + extraLen + commentLen
        }

        guard let method = foundMethod, foundCompSize > 0, foundUncompSize > 0 else {
            throw LiteRTDispatchError.downloadFailed("Entry \(entryName) not found in archive.")
        }

        let (localHeaderData, _) = try await fetchRange(foundLocalOffset, foundLocalOffset + 29)
        let lh = [UInt8](localHeaderData)
        guard lh.count == 30, lh[0] == 0x50, lh[1] == 0x4b, lh[2] == 0x03, lh[3] == 0x04 else {
            throw LiteRTDispatchError.downloadFailed("Invalid ZIP local file header.")
        }
        let lhNameLen = Int64(readUInt16(lh, 26))
        let lhExtraLen = Int64(readUInt16(lh, 28))
        let dataStart = foundLocalOffset + 30 + lhNameLen + lhExtraLen
        let (payload, _) = try await fetchRange(dataStart, dataStart + foundCompSize - 1)

        if method == 0 {
            return payload
        }
        guard method == 8 else {
            throw LiteRTDispatchError.downloadFailed("Unsupported ZIP compression method \(method).")
        }

        var output = Data(count: foundUncompSize)
        let decodedSize = output.withUnsafeMutableBytes { dstBuf -> Int in
            payload.withUnsafeBytes { srcBuf -> Int in
                guard let dstBase = dstBuf.bindMemory(to: UInt8.self).baseAddress,
                      let srcBase = srcBuf.bindMemory(to: UInt8.self).baseAddress else {
                    return 0
                }
                return compression_decode_buffer(
                    dstBase, foundUncompSize,
                    srcBase, payload.count,
                    nil,
                    COMPRESSION_ZLIB
                )
            }
        }
        guard decodedSize == foundUncompSize else {
            throw LiteRTDispatchError.downloadFailed("Deflate decompression failed (\(decodedSize) != \(foundUncompSize)).")
        }
        return output
    }
}
