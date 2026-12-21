import Accelerate
import CLiteRTBridge
import Compression
import Darwin
import Foundation

// MARK: - .litertlm Container Reader (Zero-Dependency FlatBuffer Section Table)

internal struct LiteRTLMSection: Sendable {
    let dataType: UInt8
    let beginOffset: UInt64
    let endOffset: UInt64
    let metadata: [String: String]

    var byteCount: Int {
        endOffset >= beginOffset ? Int(endOffset - beginOffset) : 0
    }
}

internal enum LiteRTLMArchiveReader {
    /// Parses the section directory from a `.litertlm` archive header without reading model weights into RAM.
    static func parseSections(at fileURL: URL) throws -> [LiteRTLMSection] {
        let fh = try FileHandle(forReadingFrom: fileURL)
        defer { try? fh.close() }

        guard let fixedHeader = try fh.read(upToCount: 32), fixedHeader.count == 32 else {
            throw Qwen3ASRError.runtimeError("Invalid .litertlm file: truncated header.")
        }
        let magic = String(decoding: fixedHeader[0..<8], as: UTF8.self)
        guard magic == "LITERTLM" else {
            throw Qwen3ASRError.runtimeError("Invalid .litertlm file: bad magic '\(magic)'.")
        }
        let headerEndOffset = fixedHeader.withUnsafeBytes { raw -> UInt64 in
            raw.loadUnaligned(fromByteOffset: 24, as: UInt64.self)
        }
        guard headerEndOffset > 32 && headerEndOffset <= 16 * 1024 * 1024 else {
            throw Qwen3ASRError.runtimeError("Invalid .litertlm header length: \(headerEndOffset).")
        }

        try fh.seek(toOffset: 32)
        let fbLength = Int(headerEndOffset - 32)
        guard let fb = try fh.read(upToCount: fbLength), fb.count == fbLength else {
            throw Qwen3ASRError.runtimeError("Truncated .litertlm metadata header.")
        }

        return try fb.withUnsafeBytes { raw -> [LiteRTLMSection] in
            guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return [] }
            let count = raw.count

            func u16(_ o: Int) -> UInt16 {
                guard o >= 0 && o + 2 <= count else { return 0 }
                return raw.loadUnaligned(fromByteOffset: o, as: UInt16.self)
            }
            func u32(_ o: Int) -> UInt32 {
                guard o >= 0 && o + 4 <= count else { return 0 }
                return raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)
            }
            func i32(_ o: Int) -> Int32 {
                guard o >= 0 && o + 4 <= count else { return 0 }
                return raw.loadUnaligned(fromByteOffset: o, as: Int32.self)
            }
            func u64(_ o: Int) -> UInt64 {
                guard o >= 0 && o + 8 <= count else { return 0 }
                return raw.loadUnaligned(fromByteOffset: o, as: UInt64.self)
            }
            func tableField(_ tablePos: Int, _ fieldIdx: Int) -> Int? {
                guard tablePos >= 0 && tablePos + 4 <= count else { return nil }
                let vtableRel = Int(i32(tablePos))
                let vtablePos = tablePos - vtableRel
                guard vtablePos >= 0 && vtablePos + 4 <= count else { return nil }
                let vtableLen = Int(u16(vtablePos))
                let slotPos = vtablePos + 4 + fieldIdx * 2
                guard slotPos + 2 <= vtablePos + vtableLen else { return nil }
                let fieldOff = Int(u16(slotPos))
                guard fieldOff > 0 else { return nil }
                let absPos = tablePos + fieldOff
                return absPos < count ? absPos : nil
            }
            func readString(_ fieldPos: Int) -> String? {
                let strPos = fieldPos + Int(u32(fieldPos))
                guard strPos >= 0 && strPos + 4 <= count else { return nil }
                let len = Int(u32(strPos))
                guard len >= 0 && strPos + 4 + len <= count else { return nil }
                let ptr = UnsafeBufferPointer(start: base.advanced(by: strPos + 4), count: len)
                return String(decoding: ptr, as: UTF8.self)
            }
            func readVector(_ fieldPos: Int) -> (start: Int, length: Int)? {
                let vecPos = fieldPos + Int(u32(fieldPos))
                guard vecPos >= 0 && vecPos + 4 <= count else { return nil }
                let len = Int(u32(vecPos))
                guard len >= 0 && vecPos + 4 + len * 4 <= count else { return nil }
                return (vecPos + 4, len)
            }

            let root = Int(u32(0))
            guard let secMetaField = tableField(root, 1) else {
                throw Qwen3ASRError.runtimeError("Missing SectionMetadata in .litertlm header.")
            }
            let secMeta = secMetaField + Int(u32(secMetaField))
            guard let objectsField = tableField(secMeta, 0),
                  let vec = readVector(objectsField) else {
                throw Qwen3ASRError.runtimeError("Missing section objects in .litertlm header.")
            }

            var sections: [LiteRTLMSection] = []
            sections.reserveCapacity(vec.length)

            for i in 0..<vec.length {
                let elemPtr = vec.start + i * 4
                let secObj = elemPtr + Int(u32(elemPtr))

                let beginOff = tableField(secObj, 1).map { u64($0) } ?? 0
                let endOff = tableField(secObj, 2).map { u64($0) } ?? 0
                let dtype = tableField(secObj, 3).map { base[$0] } ?? 0

                var kv: [String: String] = [:]
                if let itemsField = tableField(secObj, 0),
                   let iv = readVector(itemsField) {
                    for j in 0..<iv.length {
                        let kp = iv.start + j * 4
                        let kt = kp + Int(u32(kp))
                        guard let kf = tableField(kt, 0), let key = readString(kf) else { continue }
                        let vtype = tableField(kt, 1).map { base[$0] } ?? 0
                        if (vtype == 9 || vtype == 11), let vf = tableField(kt, 2) {
                            let vt = vf + Int(u32(vf))
                            if let sf = tableField(vt, 0), let val = readString(sf) {
                                kv[key] = val
                            }
                        }
                    }
                }
                sections.append(LiteRTLMSection(dataType: dtype, beginOffset: beginOff, endOffset: endOff, metadata: kv))
            }
            return sections
        }
    }

    /// Decompresses the `HF_Tokenizer_Zlib` section (8-byte LE uncompressed length + zlib stream).
    static func decompressHFTokenizer(basePointer: UnsafePointer<UInt8>, section: LiteRTLMSection) throws -> Data {
        guard section.byteCount > 12 else {
            throw Qwen3ASRError.runtimeError("Invalid HF_Tokenizer_Zlib section size.")
        }
        let secPtr = basePointer.advanced(by: Int(section.beginOffset))
        var expectedLen: UInt64 = 0
        memcpy(&expectedLen, secPtr, MemoryLayout<UInt64>.size)
        guard expectedLen > 0 && expectedLen <= 128 * 1024 * 1024 else {
            throw Qwen3ASRError.runtimeError("Invalid decompressed tokenizer length: \(expectedLen).")
        }

        // Apple's `COMPRESSION_ZLIB` expects raw RFC 1951 deflate bytes (skip the 2-byte zlib header 0x78 0x9c).
        let zlibHeaderSkip = (secPtr[8] == 0x78) ? 2 : 0
        let deflateOffset = 8 + zlibHeaderSkip
        let deflateCount = section.byteCount - deflateOffset
        guard deflateCount > 0 else {
            throw Qwen3ASRError.runtimeError("Truncated compressed tokenizer payload.")
        }

        var output = Data(count: Int(expectedLen))
        let decodedSize: Int = output.withUnsafeMutableBytes { dstRaw in
            guard let dst = dstRaw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return 0 }
            return compression_decode_buffer(
                dst,
                Int(expectedLen),
                secPtr.advanced(by: deflateOffset),
                deflateCount,
                nil,
                COMPRESSION_ZLIB
            )
        }
        guard decodedSize > 0 else {
            throw Qwen3ASRError.runtimeError("Failed to decompress HF_Tokenizer_Zlib from .litertlm archive.")
        }
        if decodedSize < output.count {
            output.count = decodedSize
        }
        return output
    }
}

// MARK: - Whisper-Style 128-bin Slaney Log-Mel Frontend (Accelerate / vDSP)

internal final class Qwen3WhisperLogMel: @unchecked Sendable {
    static let bins = 128
    static let nfft = 400
    static let hop = 160
    static let freqs = 201
    static let windowFrames = 500        // 5.0 seconds @ 16 kHz / 160 hop
    static let windowSamples = 80_000    // 5.0 seconds @ 16 kHz

    private let cosT: [Float]
    private let sinT: [Float]
    private let filters: [Float]

    init() {
        let n = Self.nfft
        let f = Self.freqs
        var c = [Float](repeating: 0, count: f * n)
        var s = [Float](repeating: 0, count: f * n)
        for k in 0..<f {
            for t in 0..<n {
                let w = 0.5 - 0.5 * cos(2.0 * Double.pi * Double(t) / Double(n))
                let a = 2.0 * Double.pi * Double((k * t) % n) / Double(n)
                c[k * n + t] = Float(w * cos(a))
                s[k * n + t] = Float(w * sin(a))
            }
        }
        self.cosT = c
        self.sinT = s

        let logStep = log(6.4) / 27.0
        func toMel(_ hz: Double) -> Double {
            hz < 1000.0 ? hz * 3.0 / 200.0 : 15.0 + log(hz / 1000.0) / logStep
        }
        func toHz(_ m: Double) -> Double {
            m < 15.0 ? m * 200.0 / 3.0 : 1000.0 * exp(logStep * (m - 15.0))
        }
        let topMel = toMel(8000.0)
        let pts = (0..<(Self.bins + 2)).map { toHz(topMel * Double($0) / Double(Self.bins + 1)) }
        var fb = [Float](repeating: 0, count: Self.bins * f)
        for m in 0..<Self.bins {
            for k in 0..<f {
                let hz = Double(k) * 8000.0 / Double(f - 1)
                let v = min(
                    (hz - pts[m]) / (pts[m + 1] - pts[m]),
                    (pts[m + 2] - hz) / (pts[m + 2] - pts[m + 1])
                )
                fb[m * f + k] = Float(max(0.0, v) * 2.0 / (pts[m + 2] - pts[m]))
            }
        }
        self.filters = fb
    }

    /// Computes a fixed `[1, 128, 500]` Whisper-normalized Slaney log-mel spectrogram for a 5.0-second window.
    /// Shorter inputs are zero-padded to 5.0s; longer inputs are clipped to the first 5.0s.
    func computeFixed5s(samples: ArraySlice<Float>) -> [Float] {
        let n = Self.nfft
        let f = Self.freqs
        let frames = Self.windowFrames
        let target = Self.windowSamples

        var s = [Float](repeating: 0, count: target)
        let copyCount = min(target, samples.count)
        if copyCount > 0 {
            samples.withUnsafeBufferPointer { src in
                if let srcBase = src.baseAddress {
                    s.withUnsafeMutableBufferPointer { dst in
                        dst.baseAddress?.update(from: srcBase, count: copyCount)
                    }
                }
            }
        }

        let pad = n / 2
        var padded = [Float](repeating: 0, count: target + 2 * pad)
        for i in 0..<pad { padded[i] = s[pad - i] }
        for i in 0..<target { padded[pad + i] = s[i] }
        for i in 0..<pad { padded[pad + target + i] = s[target - 2 - i] }

        var cols = [Float](repeating: 0, count: n * frames)
        for t in 0..<frames {
            let base = t * Self.hop
            for i in 0..<n { cols[i * frames + t] = padded[base + i] }
        }

        var re = [Float](repeating: 0, count: f * frames)
        var im = [Float](repeating: 0, count: f * frames)
        vDSP_mmul(cosT, 1, cols, 1, &re, 1, vDSP_Length(f), vDSP_Length(frames), vDSP_Length(n))
        vDSP_mmul(sinT, 1, cols, 1, &im, 1, vDSP_Length(f), vDSP_Length(frames), vDSP_Length(n))
        for i in 0..<re.count { re[i] = re[i] * re[i] + im[i] * im[i] }

        var mel = [Float](repeating: 0, count: Self.bins * frames)
        vDSP_mmul(filters, 1, re, 1, &mel, 1, vDSP_Length(Self.bins), vDSP_Length(frames), vDSP_Length(f))

        var top: Float = -.infinity
        for i in 0..<mel.count {
            let v = log10(max(mel[i], 1e-10))
            mel[i] = v
            if v > top { top = v }
        }
        let floorVal = top - 8.0
        for i in 0..<mel.count {
            mel[i] = (max(mel[i], floorVal) + 4.0) / 4.0
        }
        return mel
    }
}

// MARK: - Pure LiteRT C API Runner for litert-community/Qwen3-ASR-0.6B (.litertlm)

/// Executes `litert-community/Qwen3-ASR-0.6B` (`qwen3_asr_0.6b_5s_i8.litertlm`) 100% on-device
/// via Google LiteRT C API (Metal GPU with automatic CPU fallback) - zero CoreML/CoreAI dependencies.
internal final class Qwen3LiteRTASRRunner: @unchecked Sendable {
    let activeBackend: HardwareBackend

    private let fd: Int32
    private let mappedBase: UnsafeMutableRawPointer
    private let mappedSize: Int

    private var env: LiteRtEnvironment?
    private var encModel: LiteRtModel?
    private var embModel: LiteRtModel?
    private var llmModel: LiteRtModel?
    private var encCompiled: LiteRtCompiledModel?
    private var embCompiled: LiteRtCompiledModel?
    private var llmCompiled: LiteRtCompiledModel?

    private var encInBuf: LiteRtTensorBuffer?
    private var encOutBuf: LiteRtTensorBuffer?
    private var embInBuf: LiteRtTensorBuffer?
    private var embOutBuf: LiteRtTensorBuffer?
    private var preEmbBuf: LiteRtTensorBuffer?
    private var prePosBuf: LiteRtTensorBuffer?
    private var preMaskBuf: LiteRtTensorBuffer?
    private var decEmbBuf: LiteRtTensorBuffer?
    private var decPosBuf: LiteRtTensorBuffer?
    private var decMaskBuf: LiteRtTensorBuffer?
    private var decLogitsBuf: LiteRtTensorBuffer?
    private var kvBuffersA: [LiteRtTensorBuffer] = []
    private var kvBuffersB: [LiteRtTensorBuffer] = []

    private let prefillSigIdx: LiteRtParamIndex
    private let decodeSigIdx: LiteRtParamIndex
    private let hiddenSize: Int
    private let vocabSize: Int
    private let audioTokenCount: Int
    private let prefillLen: Int
    private let maxSeqLen: Int
    private let kvTensorCount: Int

    private let logMel = Qwen3WhisperLogMel()
    private let idToPiece: [Int: String]
    private let byteMap: [Character: UInt8]

    // Fixed Qwen3-ASR ChatML prompt token IDs:
    // <|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|> [73 audio tokens] <|audio_end|><|im_end|>\n<|im_start|>assistant\n
    private let prefixTokenIDs: [Int32] = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
    private let suffixTokenIDs: [Int32] = [151670, 151645, 198, 151644, 77091, 198]
    private let eosTokenIDs: Set<Int> = [151643, 151645]
    private let prefixEmbeddings: [[Float]]
    private let suffixEmbeddings: [[Float]]

    // Scratch host buffers reused across windows
    private var audioEmbScratch: [Float]
    private var promptEmbScratch: [Float]
    private var preMaskScratch: [Float]
    private var prePosScratch: [Int32]
    private var decMaskScratch: [Float]
    private var logitsScratch: [Float]

    init(modelURL: URL, cacheDirPath: String) throws {
        // 1. Parse .litertlm section directory
        let sections = try LiteRTLMArchiveReader.parseSections(at: modelURL)
        guard let encSec = sections.first(where: { $0.metadata["model_type"] == "tf_lite_audio_encoder_hw" }),
              let embSec = sections.first(where: { $0.metadata["model_type"] == "tf_lite_embedder" }),
              let llmSec = sections.first(where: { $0.metadata["model_type"] == "tf_lite_prefill_decode" }),
              let tokSec = sections.first(where: { $0.dataType == 6 }) else {
            throw Qwen3ASRError.runtimeError("Required Qwen3-ASR sections not found in \(modelURL.lastPathComponent).")
        }

        // 2. Memory-map the .litertlm archive (read-only, zero weight duplication)
        let openedFD = open(modelURL.path, O_RDONLY)
        guard openedFD >= 0 else {
            throw Qwen3ASRError.runtimeError("Unable to open \(modelURL.path).")
        }
        var sb = stat()
        guard fstat(openedFD, &sb) == 0, sb.st_size > 0 else {
            close(openedFD)
            throw Qwen3ASRError.runtimeError("Unable to stat \(modelURL.path).")
        }
        let fileSize = Int(sb.st_size)
        let mapped = mmap(nil, fileSize, PROT_READ, MAP_PRIVATE, openedFD, 0)
        guard let mapped, mapped != MAP_FAILED else {
            close(openedFD)
            throw Qwen3ASRError.runtimeError("Failed to mmap \(modelURL.lastPathComponent).")
        }

        // Local cleanup handles so throwing mid-init releases resources without capturing `self`
        var ownedEnv: LiteRtEnvironment?
        var ownedModels: [LiteRtModel] = []
        var ownedCompiled: [LiteRtCompiledModel] = []
        var ownedBuffers: [LiteRtTensorBuffer] = []
        var initSucceeded = false
        defer {
            if !initSucceeded {
                for b in ownedBuffers { LiteRtDestroyTensorBuffer(b) }
                for c in ownedCompiled { LiteRtDestroyCompiledModel(c) }
                for m in ownedModels { LiteRtDestroyModel(m) }
                if let e = ownedEnv { LiteRtDestroyEnvironment(e) }
                munmap(mapped, fileSize)
                close(openedFD)
            }
        }

        let baseBytes = mapped.assumingMemoryBound(to: UInt8.self)

        // 3. Decompress and parse Qwen3 Hugging Face BPE tokenizer from HF_Tokenizer_Zlib
        let tokData = try LiteRTLMArchiveReader.decompressHFTokenizer(basePointer: baseBytes, section: tokSec)
        guard let tokJSON = try JSONSerialization.jsonObject(with: tokData) as? [String: Any],
              let modelDict = tokJSON["model"] as? [String: Any],
              let vocab = modelDict["vocab"] as? [String: Int] else {
            throw Qwen3ASRError.runtimeError("Could not parse embedded Qwen3 tokenizer.json.")
        }
        var pieceMap = [Int: String](minimumCapacity: vocab.count + 128)
        for (piece, id) in vocab {
            pieceMap[id] = piece
        }
        if let added = tokJSON["added_tokens"] as? [[String: Any]] {
            for item in added {
                if let id = item["id"] as? Int, let content = item["content"] as? String {
                    pieceMap[id] = content
                }
            }
        }
        self.idToPiece = pieceMap

        var bMap = [Character: UInt8](minimumCapacity: 256)
        var bs = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var extra = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
        }
        for (b, c) in zip(bs, cs) {
            if let scalar = UnicodeScalar(c) {
                bMap[Character(scalar)] = UInt8(b)
            }
        }
        self.byteMap = bMap

        // 4. Create LiteRT Environment with compiler cache directory
        var createdEnv: LiteRtEnvironment?
        try cacheDirPath.withCString { cacheCStr in
            var opts = [
                LiteRtEnvOption(
                    tag: kLiteRtEnvOptionTagCompilerCacheDir,
                    value: LiteRtAny(type: kLiteRtAnyTypeString, .init(str_value: cacheCStr))
                )
            ]
            try Self.check(
                opts.withUnsafeBufferPointer { buf in
                    LiteRtCreateEnvironment(Int32(buf.count), buf.baseAddress, &createdEnv)
                },
                "LiteRtCreateEnvironment"
            )
        }
        guard let createdEnv else {
            throw Qwen3ASRError.runtimeError("LiteRtCreateEnvironment returned nil.")
        }
        ownedEnv = createdEnv

        // 5. Create LiteRtModel handles straight from mmap'd slices
        var encM: LiteRtModel?
        var embM: LiteRtModel?
        var llmM: LiteRtModel?
        try Self.check(
            LiteRtCreateModelFromBuffer(createdEnv, baseBytes.advanced(by: Int(encSec.beginOffset)), encSec.byteCount, &encM),
            "LiteRtCreateModelFromBuffer(audio_encoder)"
        )
        if let encM { ownedModels.append(encM) }
        try Self.check(
            LiteRtCreateModelFromBuffer(createdEnv, baseBytes.advanced(by: Int(embSec.beginOffset)), embSec.byteCount, &embM),
            "LiteRtCreateModelFromBuffer(embedder)"
        )
        if let embM { ownedModels.append(embM) }
        try Self.check(
            LiteRtCreateModelFromBuffer(createdEnv, baseBytes.advanced(by: Int(llmSec.beginOffset)), llmSec.byteCount, &llmM),
            "LiteRtCreateModelFromBuffer(prefill_decode)"
        )
        if let llmM { ownedModels.append(llmM) }
        guard let encM, let embM, let llmM else {
            throw Qwen3ASRError.runtimeError("Failed to materialize embedded TFLite sub-models.")
        }

        // 6. Inspect signatures & tensor dimensions dynamically
        let encOutType = try Self.outputTensorType(model: encM, sigIndex: 0, outputIndex: 0)
        self.audioTokenCount = encOutType.layout.rank >= 2 ? Int(encOutType.layout.dimensions.1) : 73
        self.hiddenSize = encOutType.layout.rank >= 3 ? Int(encOutType.layout.dimensions.2) : 1024

        var numLLMSigs: LiteRtParamIndex = 0
        try Self.check(LiteRtGetNumModelSignatures(llmM, &numLLMSigs), "LiteRtGetNumModelSignatures")
        var foundPrefill: LiteRtParamIndex = 0
        var foundDecode: LiteRtParamIndex = 1
        for s in 0..<numLLMSigs {
            var sig: LiteRtSignature?
            var keyPtr: UnsafePointer<CChar>?
            if LiteRtGetModelSignature(llmM, s, &sig) == kLiteRtStatusOk,
               let sig,
               LiteRtGetSignatureKey(sig, &keyPtr) == kLiteRtStatusOk,
               let keyPtr {
                let key = String(cString: keyPtr)
                if key.hasPrefix("prefill") {
                    foundPrefill = s
                } else if key == "decode" {
                    foundDecode = s
                }
            }
        }
        self.prefillSigIdx = foundPrefill
        self.decodeSigIdx = foundDecode

        let preEmbType = try Self.inputTensorType(model: llmM, sigIndex: foundPrefill, inputIndex: 0)
        self.prefillLen = preEmbType.layout.rank >= 2 ? Int(preEmbType.layout.dimensions.1) : 128

        let preMaskType = try Self.inputTensorType(model: llmM, sigIndex: foundPrefill, inputIndex: 2)
        self.maxSeqLen = preMaskType.layout.rank >= 4 ? Int(preMaskType.layout.dimensions.3) : 512

        var preSig: LiteRtSignature?
        try Self.check(LiteRtGetModelSignature(llmM, foundPrefill, &preSig), "LiteRtGetModelSignature(prefill)")
        var numPreOuts: LiteRtParamIndex = 0
        try Self.check(LiteRtGetNumSignatureOutputs(preSig, &numPreOuts), "LiteRtGetNumSignatureOutputs(prefill)")
        self.kvTensorCount = Int(numPreOuts)

        let logitsType = try Self.outputTensorType(model: llmM, sigIndex: foundDecode, outputIndex: LiteRtParamIndex(self.kvTensorCount))
        self.vocabSize = logitsType.layout.rank >= 3 ? Int(logitsType.layout.dimensions.2) : 151_936

        // 7. Compile audio encoder + Qwen3 LM on Metal GPU first (with automatic CPU fallback)
        var compiledEnc: LiteRtCompiledModel?
        var compiledLLM: LiteRtCompiledModel?
        var chosenBackend: HardwareBackend = .gpu

        do {
            compiledEnc = try Self.compile(env: createdEnv, model: encM, accelerators: Int32(kLiteRtHwAcceleratorGpu.rawValue | kLiteRtHwAcceleratorCpu.rawValue))
            compiledLLM = try Self.compile(env: createdEnv, model: llmM, accelerators: Int32(kLiteRtHwAcceleratorGpu.rawValue | kLiteRtHwAcceleratorCpu.rawValue))
            chosenBackend = .gpu
        } catch {
            if let c = compiledEnc { LiteRtDestroyCompiledModel(c); compiledEnc = nil }
            if let c = compiledLLM { LiteRtDestroyCompiledModel(c); compiledLLM = nil }
            compiledEnc = try Self.compile(env: createdEnv, model: encM, accelerators: Int32(kLiteRtHwAcceleratorCpu.rawValue))
            compiledLLM = try Self.compile(env: createdEnv, model: llmM, accelerators: Int32(kLiteRtHwAcceleratorCpu.rawValue))
            chosenBackend = .cpu
        }

        // Embedder is a single-row lookup (<0.05ms on CPU), keeping GPU command queue dedicated to encoder/LM
        let compiledEmb = try Self.compile(env: createdEnv, model: embM, accelerators: Int32(kLiteRtHwAcceleratorCpu.rawValue))
        guard let compiledEnc, let compiledLLM else {
            LiteRtDestroyCompiledModel(compiledEmb)
            throw Qwen3ASRError.runtimeError("Compiled models unavailable.")
        }
        ownedCompiled = [compiledEnc, compiledEmb, compiledLLM]

        // 8. Allocate reusable tensor buffers (GPU-resident ping-pong KV caches)
        func track(_ buf: LiteRtTensorBuffer) -> LiteRtTensorBuffer {
            ownedBuffers.append(buf)
            return buf
        }
        let lEncIn = track(try Self.makeBuffer(env: createdEnv, model: encM, compiled: compiledEnc, sigIndex: 0, index: 0, isOutput: false))
        let lEncOut = track(try Self.makeBuffer(env: createdEnv, model: encM, compiled: compiledEnc, sigIndex: 0, index: 0, isOutput: true))
        let lEmbIn = track(try Self.makeBuffer(env: createdEnv, model: embM, compiled: compiledEmb, sigIndex: 0, index: 0, isOutput: false))
        let lEmbOut = track(try Self.makeBuffer(env: createdEnv, model: embM, compiled: compiledEmb, sigIndex: 0, index: 0, isOutput: true))

        let lPreEmb = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundPrefill, index: 0, isOutput: false))
        let lPrePos = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundPrefill, index: 1, isOutput: false))
        let lPreMask = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundPrefill, index: 2, isOutput: false))

        let lDecEmb = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundDecode, index: 0, isOutput: false))
        let lDecPos = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundDecode, index: 1, isOutput: false))
        let lDecMask = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundDecode, index: 2, isOutput: false))
        let lDecLogits = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundDecode, index: LiteRtParamIndex(self.kvTensorCount), isOutput: true))

        var kvA: [LiteRtTensorBuffer] = []
        var kvB: [LiteRtTensorBuffer] = []
        kvA.reserveCapacity(self.kvTensorCount)
        kvB.reserveCapacity(self.kvTensorCount)
        for i in 0..<self.kvTensorCount {
            let a = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundPrefill, index: LiteRtParamIndex(3 + i), isOutput: false))
            let b = track(try Self.makeBuffer(env: createdEnv, model: llmM, compiled: compiledLLM, sigIndex: foundPrefill, index: LiteRtParamIndex(i), isOutput: true))
            kvA.append(a)
            kvB.append(b)
        }

        // 9. Pre-allocate host scratch arrays & pre-cache fixed ChatML prompt embeddings
        let lPrePosScratch = (0..<self.prefillLen).map { Int32($0) }

        // FP16-safe causal lower-triangular mask for prefill_128 (never all-masked so Metal FP16 softmax stays NaN-free)
        let maskNeg: Float = -1e4
        var preMask = [Float](repeating: maskNeg, count: self.prefillLen * self.maxSeqLen)
        for q in 0..<self.prefillLen {
            let rowBase = q * self.maxSeqLen
            let upper = min(q, self.maxSeqLen - 1)
            for k in 0...upper {
                preMask[rowBase + k] = 0.0
            }
        }

        // Pre-compute prefix & suffix token embeddings once
        var cachedPrefix: [[Float]] = []
        cachedPrefix.reserveCapacity(prefixTokenIDs.count)
        for tid in prefixTokenIDs {
            cachedPrefix.append(try Self.embedToken(tid, embCompiled: compiledEmb, inBuf: lEmbIn, outBuf: lEmbOut, hiddenSize: self.hiddenSize))
        }
        var cachedSuffix: [[Float]] = []
        cachedSuffix.reserveCapacity(suffixTokenIDs.count)
        for tid in suffixTokenIDs {
            cachedSuffix.append(try Self.embedToken(tid, embCompiled: compiledEmb, inBuf: lEmbIn, outBuf: lEmbOut, hiddenSize: self.hiddenSize))
        }

        // Write static prefill position & mask buffers once (identical for every 5s window)
        try Self.writeBuffer(lPrePos, array: lPrePosScratch)
        try Self.writeBuffer(lPreMask, array: preMask)

        // Commit all stored properties after all throwing setup steps have succeeded
        self.fd = openedFD
        self.mappedBase = mapped
        self.mappedSize = fileSize
        self.activeBackend = chosenBackend
        self.env = createdEnv
        self.encModel = encM
        self.embModel = embM
        self.llmModel = llmM
        self.encCompiled = compiledEnc
        self.embCompiled = compiledEmb
        self.llmCompiled = compiledLLM
        self.encInBuf = lEncIn
        self.encOutBuf = lEncOut
        self.embInBuf = lEmbIn
        self.embOutBuf = lEmbOut
        self.preEmbBuf = lPreEmb
        self.prePosBuf = lPrePos
        self.preMaskBuf = lPreMask
        self.decEmbBuf = lDecEmb
        self.decPosBuf = lDecPos
        self.decMaskBuf = lDecMask
        self.decLogitsBuf = lDecLogits
        self.kvBuffersA = kvA
        self.kvBuffersB = kvB
        self.audioEmbScratch = [Float](repeating: 0, count: self.audioTokenCount * self.hiddenSize)
        self.promptEmbScratch = [Float](repeating: 0, count: self.prefillLen * self.hiddenSize)
        self.prePosScratch = lPrePosScratch
        self.preMaskScratch = preMask
        self.decMaskScratch = [Float](repeating: 0, count: self.maxSeqLen)
        self.logitsScratch = [Float](repeating: 0, count: self.vocabSize)
        self.prefixEmbeddings = cachedPrefix
        self.suffixEmbeddings = cachedSuffix

        initSucceeded = true
    }

    deinit {
        releaseResources()
        munmap(mappedBase, mappedSize)
        close(fd)
    }

    private func releaseResources() {
        for b in kvBuffersA { LiteRtDestroyTensorBuffer(b) }
        for b in kvBuffersB { LiteRtDestroyTensorBuffer(b) }
        kvBuffersA = []
        kvBuffersB = []
        let singleBufs = [encInBuf, encOutBuf, embInBuf, embOutBuf, preEmbBuf, prePosBuf, preMaskBuf, decEmbBuf, decPosBuf, decMaskBuf, decLogitsBuf]
        for b in singleBufs { if let b { LiteRtDestroyTensorBuffer(b) } }
        encInBuf = nil; encOutBuf = nil; embInBuf = nil; embOutBuf = nil
        preEmbBuf = nil; prePosBuf = nil; preMaskBuf = nil
        decEmbBuf = nil; decPosBuf = nil; decMaskBuf = nil; decLogitsBuf = nil

        if let c = llmCompiled { LiteRtDestroyCompiledModel(c); llmCompiled = nil }
        if let c = embCompiled { LiteRtDestroyCompiledModel(c); embCompiled = nil }
        if let c = encCompiled { LiteRtDestroyCompiledModel(c); encCompiled = nil }
        if let m = llmModel { LiteRtDestroyModel(m); llmModel = nil }
        if let m = embModel { LiteRtDestroyModel(m); embModel = nil }
        if let m = encModel { LiteRtDestroyModel(m); encModel = nil }
        if let e = env { LiteRtDestroyEnvironment(e); env = nil }
    }

    /// Transcribes a single audio slice of up to 5.0 seconds (`<= 80,000` samples @ 16 kHz mono).
    func transcribeWindow5s(
        _ floatSamples: ArraySlice<Float>,
        maxOutputTokens: Int = 128
    ) throws -> Qwen3ASREngine.ChunkOutput {
        guard floatSamples.count >= 400,
              let encCompiled, let embCompiled, let llmCompiled,
              let encInBuf, let encOutBuf, let embInBuf, let embOutBuf,
              let preEmbBuf, let prePosBuf, let preMaskBuf,
              let decEmbBuf, let decPosBuf, let decMaskBuf, let decLogitsBuf else {
            return Qwen3ASREngine.ChunkOutput(language: nil, text: "")
        }

        // 1. Compute 128x500 Whisper log-mel spectrogram & encode on Metal GPU
        let mel = logMel.computeFixed5s(samples: floatSamples)
        try Self.writeBuffer(encInBuf, array: mel)
        var encIns: [LiteRtTensorBuffer?] = [encInBuf]
        var encOuts: [LiteRtTensorBuffer?] = [encOutBuf]
        try Self.check(
            LiteRtRunCompiledModel(encCompiled, 0, 1, &encIns, 1, &encOuts),
            "LiteRtRunCompiledModel(audio_encoder)"
        )
        try Self.readBuffer(encOutBuf, into: &audioEmbScratch)

        // 2. Assemble prompt embeddings:
        //    [0..<9] prefix + [9..<82] audio + [82..<87] first 5 suffix tokens -> prefill_128
        //    Token 87 (final '\n', id=198) -> first decode step to obtain initial logits
        let prefillValidTokens = prefixEmbeddings.count + audioTokenCount + (suffixEmbeddings.count - 1)
        guard prefillValidTokens <= prefillLen else {
            throw Qwen3ASRError.runtimeError("Prompt length \(prefillValidTokens) exceeds prefill_128 capacity.")
        }

        promptEmbScratch.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            memset(base, 0, dst.count * MemoryLayout<Float>.size)
            var tokCursor = 0
            for vec in prefixEmbeddings {
                vec.withUnsafeBufferPointer { src in
                    if let s = src.baseAddress {
                        base.advanced(by: tokCursor * hiddenSize).update(from: s, count: hiddenSize)
                    }
                }
                tokCursor += 1
            }
            audioEmbScratch.withUnsafeBufferPointer { src in
                if let s = src.baseAddress {
                    base.advanced(by: tokCursor * hiddenSize).update(from: s, count: audioTokenCount * hiddenSize)
                }
            }
            tokCursor += audioTokenCount
            for i in 0..<(suffixEmbeddings.count - 1) {
                suffixEmbeddings[i].withUnsafeBufferPointer { src in
                    if let s = src.baseAddress {
                        base.advanced(by: tokCursor * hiddenSize).update(from: s, count: hiddenSize)
                    }
                }
                tokCursor += 1
            }
        }
        try Self.writeBuffer(preEmbBuf, array: promptEmbScratch)

        // Zero KV cache A before prefill
        for kv in kvBuffersA {
            try Self.zeroBuffer(kv)
        }

        // 3. Single-shot prefill_128 on Metal GPU
        var preIns: [LiteRtTensorBuffer?] = [preEmbBuf, prePosBuf, preMaskBuf]
        preIns.reserveCapacity(3 + kvTensorCount)
        for kv in kvBuffersA { preIns.append(kv) }
        var preOuts: [LiteRtTensorBuffer?] = kvBuffersB.map { Optional($0) }
        try Self.check(
            LiteRtRunCompiledModel(llmCompiled, prefillSigIdx, preIns.count, &preIns, preOuts.count, &preOuts),
            "LiteRtRunCompiledModel(prefill_128)"
        )

        // 4. Autoregressive greedy decode on Metal GPU with ping-pong KV buffers
        var kvInIsB = true
        var curPos = prefillValidTokens // 87
        var curEmb = suffixEmbeddings[suffixEmbeddings.count - 1]
        var generated: [Int] = []
        generated.reserveCapacity(min(maxOutputTokens, 96))

        let maskNeg: Float = -1e4
        let stepLimit = min(maxOutputTokens, maxSeqLen - curPos - 1)

        var decIns = [LiteRtTensorBuffer?](repeating: nil, count: 3 + kvTensorCount)
        var decOuts = [LiteRtTensorBuffer?](repeating: nil, count: kvTensorCount + 1)
        decIns[0] = decEmbBuf
        decIns[1] = decPosBuf
        decIns[2] = decMaskBuf
        decOuts[kvTensorCount] = decLogitsBuf

        for _ in 0..<stepLimit {
            try Task.checkCancellation()

            try Self.writeBuffer(decEmbBuf, array: curEmb)
            var posVal = Int32(curPos)
            try Self.writeScalar(decPosBuf, value: &posVal)

            for k in 0..<maxSeqLen {
                decMaskScratch[k] = (k <= curPos) ? 0.0 : maskNeg
            }
            try Self.writeBuffer(decMaskBuf, array: decMaskScratch)

            if kvInIsB {
                for i in 0..<kvTensorCount {
                    decIns[3 + i] = kvBuffersB[i]
                    decOuts[i] = kvBuffersA[i]
                }
            } else {
                for i in 0..<kvTensorCount {
                    decIns[3 + i] = kvBuffersA[i]
                    decOuts[i] = kvBuffersB[i]
                }
            }

            try Self.check(
                LiteRtRunCompiledModel(llmCompiled, decodeSigIdx, decIns.count, &decIns, decOuts.count, &decOuts),
                "LiteRtRunCompiledModel(decode)"
            )
            kvInIsB.toggle()
            curPos += 1

            try Self.readBuffer(decLogitsBuf, into: &logitsScratch)
            let nextTok = Self.argmax(logitsScratch)
            if eosTokenIDs.contains(nextTok) {
                break
            }
            generated.append(nextTok)

            if Self.hasTrailingRepetitionLoop(generated) {
                generated = Self.trimTrailingRepetition(generated)
                break
            }

            curEmb = try Self.embedToken(Int32(nextTok), embCompiled: embCompiled, inBuf: embInBuf, outBuf: embOutBuf, hiddenSize: hiddenSize)
        }

        let rawText = decodeTokens(generated)
        return Qwen3ASREngine.parseQwen3ASROutput(rawText)
    }

    // MARK: - Token Decoding & Repetition Guard

    private func decodeTokens(_ ids: [Int]) -> String {
        var bytes = [UInt8]()
        var result = ""
        func flushBytes() {
            if !bytes.isEmpty {
                result += String(decoding: bytes, as: UTF8.self)
                bytes.removeAll(keepingCapacity: true)
            }
        }
        for id in ids {
            guard let piece = idToPiece[id] else { continue }
            if id >= 151643 {
                flushBytes()
                result += piece
            } else {
                for ch in piece {
                    if let b = byteMap[ch] {
                        bytes.append(b)
                    }
                }
            }
        }
        flushBytes()
        return result
    }

    private static func hasTrailingRepetitionLoop(_ tokens: [Int]) -> Bool {
        let n = tokens.count
        for period in 1...4 {
            let needed = period * 6
            guard n >= needed else { continue }
            var allMatch = true
            let base = n - needed
            for i in 0..<(needed - period) {
                if tokens[base + i] != tokens[base + i + period] {
                    allMatch = false
                    break
                }
            }
            if allMatch { return true }
        }
        return false
    }

    private static func trimTrailingRepetition(_ tokens: [Int]) -> [Int] {
        var out = tokens
        for period in 1...4 {
            while out.count >= period * 3 {
                let n = out.count
                let tail1 = out[(n - period)..<n]
                let tail2 = out[(n - 2 * period)..<(n - period)]
                let tail3 = out[(n - 3 * period)..<(n - 2 * period)]
                if tail1.elementsEqual(tail2) && tail2.elementsEqual(tail3) {
                    out.removeLast(period)
                } else {
                    break
                }
            }
        }
        return out
    }

    private static func argmax(_ values: [Float]) -> Int {
        var maxVal: Float = -.infinity
        var maxIdx: vDSP_Length = 0
        vDSP_maxvi(values, 1, &maxVal, &maxIdx, vDSP_Length(values.count))
        return Int(maxIdx)
    }

    // MARK: - LiteRT C Helpers

    private static func check(_ status: LiteRtStatus, _ label: String) throws {
        guard status == kLiteRtStatusOk else {
            throw Qwen3ASRError.runtimeError("\(label) failed with LiteRT status \(status.rawValue).")
        }
    }

    private static func compile(
        env: LiteRtEnvironment,
        model: LiteRtModel,
        accelerators: LiteRtHwAcceleratorSet
    ) throws -> LiteRtCompiledModel {
        var opts: LiteRtOptions?
        try check(LiteRtCreateOptions(&opts), "LiteRtCreateOptions")
        guard let opts else { throw Qwen3ASRError.runtimeError("LiteRtCreateOptions returned nil.") }
        defer { LiteRtDestroyOptions(opts) }
        try check(LiteRtSetOptionsHardwareAccelerators(opts, accelerators), "LiteRtSetOptionsHardwareAccelerators")

        var compiled: LiteRtCompiledModel?
        try check(LiteRtCreateCompiledModel(env, model, opts, &compiled), "LiteRtCreateCompiledModel")
        guard let compiled else { throw Qwen3ASRError.runtimeError("LiteRtCreateCompiledModel returned nil.") }
        return compiled
    }

    private static func inputTensorType(model: LiteRtModel, sigIndex: LiteRtParamIndex, inputIndex: LiteRtParamIndex) throws -> LiteRtRankedTensorType {
        var sig: LiteRtSignature?
        try check(LiteRtGetModelSignature(model, sigIndex, &sig), "LiteRtGetModelSignature")
        var tensor: LiteRtTensor?
        try check(LiteRtGetSignatureInputTensorByIndex(sig, inputIndex, &tensor), "LiteRtGetSignatureInputTensorByIndex")
        var rtt = LiteRtRankedTensorType()
        try check(LiteRtGetRankedTensorType(tensor, &rtt), "LiteRtGetRankedTensorType")
        return rtt
    }

    private static func outputTensorType(model: LiteRtModel, sigIndex: LiteRtParamIndex, outputIndex: LiteRtParamIndex) throws -> LiteRtRankedTensorType {
        var sig: LiteRtSignature?
        try check(LiteRtGetModelSignature(model, sigIndex, &sig), "LiteRtGetModelSignature")
        var tensor: LiteRtTensor?
        try check(LiteRtGetSignatureOutputTensorByIndex(sig, outputIndex, &tensor), "LiteRtGetSignatureOutputTensorByIndex")
        var rtt = LiteRtRankedTensorType()
        try check(LiteRtGetRankedTensorType(tensor, &rtt), "LiteRtGetRankedTensorType")
        return rtt
    }

    private static func makeBuffer(
        env: LiteRtEnvironment,
        model: LiteRtModel,
        compiled: LiteRtCompiledModel,
        sigIndex: LiteRtParamIndex,
        index: LiteRtParamIndex,
        isOutput: Bool
    ) throws -> LiteRtTensorBuffer {
        var rtt = isOutput
            ? try outputTensorType(model: model, sigIndex: sigIndex, outputIndex: index)
            : try inputTensorType(model: model, sigIndex: sigIndex, inputIndex: index)
        var req: LiteRtTensorBufferRequirements?
        if isOutput {
            try check(LiteRtGetCompiledModelOutputBufferRequirements(compiled, sigIndex, index, &req), "LiteRtGetCompiledModelOutputBufferRequirements")
        } else {
            try check(LiteRtGetCompiledModelInputBufferRequirements(compiled, sigIndex, index, &req), "LiteRtGetCompiledModelInputBufferRequirements")
        }
        var buf: LiteRtTensorBuffer?
        try check(LiteRtCreateManagedTensorBufferFromRequirements(env, &rtt, req, &buf), "LiteRtCreateManagedTensorBufferFromRequirements")
        guard let buf else { throw Qwen3ASRError.runtimeError("Managed tensor buffer allocation returned nil.") }
        return buf
    }

    private static func embedToken(
        _ tokenID: Int32,
        embCompiled: LiteRtCompiledModel,
        inBuf: LiteRtTensorBuffer,
        outBuf: LiteRtTensorBuffer,
        hiddenSize: Int
    ) throws -> [Float] {
        var tid = tokenID
        try writeScalar(inBuf, value: &tid)
        var ins: [LiteRtTensorBuffer?] = [inBuf]
        var outs: [LiteRtTensorBuffer?] = [outBuf]
        try check(LiteRtRunCompiledModel(embCompiled, 0, 1, &ins, 1, &outs), "LiteRtRunCompiledModel(embedder)")
        var vec = [Float](repeating: 0, count: hiddenSize)
        try readBuffer(outBuf, into: &vec)
        return vec
    }

    private static func writeBuffer<T>(_ buffer: LiteRtTensorBuffer, array: [T]) throws {
        var ptr: UnsafeMutableRawPointer?
        try check(LiteRtLockTensorBuffer(buffer, &ptr, kLiteRtTensorBufferLockModeWrite), "LiteRtLockTensorBuffer(write)")
        defer { _ = LiteRtUnlockTensorBuffer(buffer) }
        guard let ptr else { return }
        array.withUnsafeBytes { raw in
            if let src = raw.baseAddress, raw.count > 0 {
                memcpy(ptr, src, raw.count)
            }
        }
    }

    private static func writeScalar<T>(_ buffer: LiteRtTensorBuffer, value: inout T) throws {
        var ptr: UnsafeMutableRawPointer?
        try check(LiteRtLockTensorBuffer(buffer, &ptr, kLiteRtTensorBufferLockModeWrite), "LiteRtLockTensorBuffer(writeScalar)")
        defer { _ = LiteRtUnlockTensorBuffer(buffer) }
        guard let ptr else { return }
        withUnsafeBytes(of: &value) { raw in
            if let src = raw.baseAddress {
                memcpy(ptr, src, raw.count)
            }
        }
    }

    private static func readBuffer<T>(_ buffer: LiteRtTensorBuffer, into array: inout [T]) throws {
        var ptr: UnsafeMutableRawPointer?
        try check(LiteRtLockTensorBuffer(buffer, &ptr, kLiteRtTensorBufferLockModeRead), "LiteRtLockTensorBuffer(read)")
        defer { _ = LiteRtUnlockTensorBuffer(buffer) }
        guard let ptr else { return }
        array.withUnsafeMutableBytes { dst in
            if let dstBase = dst.baseAddress, dst.count > 0 {
                memcpy(dstBase, ptr, dst.count)
            }
        }
    }

    private static func zeroBuffer(_ buffer: LiteRtTensorBuffer) throws {
        var size: Int = 0
        try check(LiteRtGetTensorBufferPackedSize(buffer, &size), "LiteRtGetTensorBufferPackedSize")
        var ptr: UnsafeMutableRawPointer?
        try check(LiteRtLockTensorBuffer(buffer, &ptr, kLiteRtTensorBufferLockModeWrite), "LiteRtLockTensorBuffer(zero)")
        defer { _ = LiteRtUnlockTensorBuffer(buffer) }
        if let ptr, size > 0 {
            memset(ptr, 0, size)
        }
    }
}
