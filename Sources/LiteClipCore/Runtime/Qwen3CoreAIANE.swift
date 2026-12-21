import Accelerate
import Foundation
#if canImport(CoreAI)
import CoreAI
#endif

/// Manifest & layout metadata for `Ray00000/Qwen3-ASR-0.6B-CoreAI-ANE`.
/// Runs both the 18-layer audio encoder (`audio_encoder.aimodel`) and 28-layer Qwen3 decoder + decoupled `lm_head`
/// (`decoder.aimodel`) 100% on the Apple Neural Engine (~20x real-time) via macOS 27+ `CoreAI.framework`.
public enum Qwen3CoreAIModelLayout {
    public static let repoID = "Ray00000/Qwen3-ASR-0.6B-CoreAI-ANE"
    public static let baseHFPath = "https://huggingface.co/Ray00000/Qwen3-ASR-0.6B-CoreAI-ANE/resolve/main/v1/qwen3-asr-0.6b"

    public static let manifestFiles: [(relativePath: String, estimatedBytes: Int64)] = [
        ("metadata.json", 814),
        ("audio_encoder.aimodel/main.hash", 32),
        ("audio_encoder.aimodel/metadata.json", 105),
        ("audio_encoder.aimodel/main.mlirb", 187_163_678),
        ("decoder.aimodel/main.hash", 32),
        ("decoder.aimodel/metadata.json", 105),
        ("decoder.aimodel/main.mlirb", 456_053_569),
        ("embed_tokens.safetensors", 155_886_496),
        ("tokenizer/tokenizer.json", 11_429_653),
        ("tokenizer/tokenizer_config.json", 997)
    ]

    public static let totalEstimatedBytes: Int64 = manifestFiles.reduce(Int64(0)) { $0 + $1.estimatedBytes }

    public static func isComplete(in folderURL: URL) -> Bool {
        let fm = FileManager.default
        for item in manifestFiles {
            let fileURL = folderURL.appendingPathComponent(item.relativePath)
            guard let attrs = try? fm.attributesOfItem(atPath: fileURL.path),
                  let size = attrs[.size] as? NSNumber,
                  size.int64Value > 0 else {
                return false
            }
        }
        return true
    }
}

// MARK: - Whisper-Style 128-bin Slaney Log-Mel Frontend (Accelerate / vDSP)

internal final class Qwen3WhisperLogMel: @unchecked Sendable {
    static let bins = 128
    static let nfft = 400
    static let hop = 160
    static let freqs = 201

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

    func compute(samples: [Float]) -> (mel: [Float], frames: Int) {
        let n = Self.nfft
        let f = Self.freqs
        let frames = samples.count / Self.hop
        let pad = n / 2
        guard frames > 0, samples.count > pad else { return ([], 0) }

        var padded = [Float](repeating: 0, count: samples.count + 2 * pad)
        for i in 0..<pad { padded[i] = samples[pad - i] }
        for i in 0..<samples.count { padded[pad + i] = samples[i] }
        for i in 0..<pad { padded[pad + samples.count + i] = samples[samples.count - 2 - i] }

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
            mel[i] = log10(max(mel[i], 1e-10))
            if mel[i] > top { top = mel[i] }
        }
        for i in 0..<mel.count {
            mel[i] = (max(mel[i], top - 8.0) + 4.0) / 4.0
        }
        return (mel, frames)
    }
}

// MARK: - Core AI ANE Engine Wrapper

internal final class Qwen3CoreAIANEEngine: @unchecked Sendable {
    #if canImport(CoreAI)
    private let impl: AnyObject
    #endif

    init(modelFolderURL: URL) async throws {
        #if canImport(CoreAI)
        if #available(macOS 27.0, *) {
            self.impl = try await Qwen3CoreAIANEImpl(modelFolderURL: modelFolderURL)
        } else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Qwen3-ASR 0.6B (Core AI ANE) requires macOS 27+ on Apple Silicon."
            ])
        }
        #else
        throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 2, userInfo: [
            NSLocalizedDescriptionKey: "CoreAI framework is not available in this build."
        ])
        #endif
    }

    func transcribeSamples(
        _ floatSamples: ArraySlice<Float>,
        maxOutputTokens: Int = 384
    ) async throws -> Qwen3ASREngine.ChunkOutput {
        #if canImport(CoreAI)
        if #available(macOS 27.0, *), let runner = impl as? Qwen3CoreAIANEImpl {
            return try await runner.transcribe(floatSamples: Array(floatSamples), maxOutputTokens: maxOutputTokens)
        }
        #endif
        throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 3, userInfo: [
            NSLocalizedDescriptionKey: "CoreAI ANE engine is unavailable."
        ])
    }
}

#if canImport(CoreAI)
@available(macOS 27.0, *)
private final class Qwen3CoreAIANEImpl: @unchecked Sendable {
    private let hiddenSize = 1024
    private let vocabSize = 151_936
    private let maxContext = 1024

    private let logMel = Qwen3WhisperLogMel()
    private let encModel: AIModel
    private let decModel: AIModel
    private let encFn: InferenceFunction
    private let ext64: InferenceFunction
    private let ext16: InferenceFunction
    private let ext8: InferenceFunction
    private let lmHead: InferenceFunction

    private let embData: Data
    private let scaleOffset: Int
    private let weightOffset: Int

    private let idToPiece: [Int: String]
    private let byteMap: [Character: UInt8]

    // Fixed Qwen3-ASR chat prompt token IDs
    private let prefixTokenIDs = [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
    private let suffixTokenIDs = [151670, 151645, 198, 151644, 77091, 198]
    private let eosTokenIDs: Set<Int> = [151643, 151645]

    init(modelFolderURL: URL) async throws {
        let encURL = modelFolderURL.appendingPathComponent("audio_encoder.aimodel")
        let decURL = modelFolderURL.appendingPathComponent("decoder.aimodel")
        let opts = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)

        // Reuse persistently cached ANE specializations when available, or specialize once and pin with `.persistent`.
        let cache = AIModelCache.default
        let enc: AIModel
        if let cached = try? cache.model(for: encURL, options: opts) {
            enc = cached
        } else {
            enc = try await AIModel.specialize(contentsOf: encURL, options: opts, cache: cache, cachePolicy: .persistent)
        }
        let dec: AIModel
        if let cached = try? cache.model(for: decURL, options: opts) {
            dec = cached
        } else {
            dec = try await AIModel.specialize(contentsOf: decURL, options: opts, cache: cache, cachePolicy: .persistent)
        }
        self.encModel = enc
        self.decModel = dec

        guard let eFn = try enc.loadFunction(named: "main"),
              let f64 = try dec.loadFunction(named: "extend_1024_64"),
              let f16 = try dec.loadFunction(named: "extend_1024_16"),
              let f8  = try dec.loadFunction(named: "extend_1024_8"),
              let lm  = try dec.loadFunction(named: "lm_head") else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "Qwen3-ASR 0.6B Core AI bundle is missing required inference functions."
            ])
        }
        self.encFn = eFn
        self.ext64 = f64
        self.ext16 = f16
        self.ext8 = f8
        self.lmHead = lm

        // Memory-map embed_tokens.safetensors (int8 weight + fp16 per-row scale)
        let embURL = modelFolderURL.appendingPathComponent("embed_tokens.safetensors")
        let data = try Data(contentsOf: embURL, options: .mappedIfSafe)
        guard data.count > 16 else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "Invalid embed_tokens.safetensors file."
            ])
        }
        let headerLen = data.withUnsafeBytes { Int($0.load(as: UInt64.self)) }
        let headerData = data.subdata(in: 8..<(8 + headerLen))
        guard let headerDict = try JSONSerialization.jsonObject(with: headerData) as? [String: Any],
              let scaleMeta = headerDict["scale"] as? [String: Any],
              let scaleOffsets = scaleMeta["data_offsets"] as? [Int],
              let weightMeta = headerDict["weight"] as? [String: Any],
              let weightOffsets = weightMeta["data_offsets"] as? [Int],
              let sOff = scaleOffsets.first,
              let wOff = weightOffsets.first else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "Could not parse safetensors header for embed_tokens.safetensors."
            ])
        }
        self.embData = data
        self.scaleOffset = 8 + headerLen + sOff
        self.weightOffset = 8 + headerLen + wOff

        // Load BPE vocab & added tokens from tokenizer/tokenizer.json
        let tokURL = modelFolderURL.appendingPathComponent("tokenizer/tokenizer.json")
        let tokData = try Data(contentsOf: tokURL)
        guard let tokJSON = try JSONSerialization.jsonObject(with: tokData) as? [String: Any],
              let modelDict = tokJSON["model"] as? [String: Any],
              let vocab = modelDict["vocab"] as? [String: Int] else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 7, userInfo: [
                NSLocalizedDescriptionKey: "Could not parse Qwen3-ASR tokenizer.json."
            ])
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
    }

    private func embedToken(_ id: Int) -> [Float16] {
        var out = [Float16](repeating: 0, count: hiddenSize)
        guard id >= 0 && id < vocabSize else { return out }
        embData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let scale = raw.load(fromByteOffset: scaleOffset + id * 2, as: Float16.self)
            let wPtr = base.advanced(by: weightOffset + id * hiddenSize).assumingMemoryBound(to: Int8.self)
            let fScale = Float(scale)
            for j in 0..<hiddenSize {
                out[j] = Float16(Float(wPtr[j]) * fScale)
            }
        }
        return out
    }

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

    private static func tokensForFrames(_ frames: Int) -> Int {
        func singleChunkTokens(_ r: Int) -> Int {
            guard r > 0 else { return 0 }
            let c1 = (r - 1) / 2 + 1
            let c2 = (c1 - 1) / 2 + 1
            let c3 = (c2 - 1) / 2 + 1
            return c3
        }
        return (frames / 100) * 13 + singleChunkTokens(frames % 100)
    }

    func transcribe(
        floatSamples: [Float],
        maxOutputTokens: Int
    ) async throws -> Qwen3ASREngine.ChunkOutput {
        guard floatSamples.count >= 400 else {
            return Qwen3ASREngine.ChunkOutput(language: nil, text: "")
        }

        let (mel, totalFrames) = logMel.compute(samples: floatSamples)
        guard totalFrames > 0 else {
            return Qwen3ASREngine.ChunkOutput(language: nil, text: "")
        }

        // 1. Encode 8-second (800-frame) mel windows on ANE
        guard case .ndArray(let melDesc)? = encFn.descriptor.inputDescriptor(of: "mel_chunks"),
              case .ndArray(let maskDesc)? = encFn.descriptor.inputDescriptor(of: "attention_mask"),
              case .ndArray(let outDesc)? = encFn.descriptor.outputDescriptor(of: "audio_embeds") else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "Missing audio encoder descriptors."
            ])
        }
        var melArr = NDArray(descriptor: melDesc)
        var maskArr = NDArray(descriptor: maskDesc)
        var outArr = NDArray(descriptor: outDesc)

        var allAudioEmbeds = [[Float16]]()
        let encMaskSentinel = Float16(-40000.0)
        var frameCursor = 0
        while frameCursor < totalFrames {
            let winFrames = min(800, totalFrames - frameCursor)
            let validTokens = min(104, Self.tokensForFrames(winFrames))
            guard validTokens > 0 else { break }

            melArr.mutableRawView().withUnsafeMutableBytes { ptr, _, strides in
                let dst = ptr.assumingMemoryBound(to: Float16.self)
                let s0 = strides[0], s2 = strides[2], s3 = strides[3]
                for c in 0..<8 {
                    let cStart = frameCursor + c * 100
                    let cLen = max(0, min(100, (frameCursor + winFrames) - cStart))
                    for b in 0..<128 {
                        let dstRow = c * s0 + b * s2
                        let srcRow = b * totalFrames + cStart
                        for t in 0..<cLen {
                            dst[dstRow + t * s3] = Float16(mel[srcRow + t])
                        }
                        for t in cLen..<100 {
                            dst[dstRow + t * s3] = Float16(0.0)
                        }
                    }
                }
            }
            maskArr.mutableRawView().withUnsafeMutableBytes { ptr, _, strides in
                let dst = ptr.assumingMemoryBound(to: Float16.self)
                let s3 = strides[3]
                for i in 0..<104 {
                    dst[i * s3] = i < validTokens ? Float16(0.0) : encMaskSentinel
                }
            }

            var encIn = InferenceFunction.Inputs()
            encIn.insert(melArr, for: "mel_chunks")
            encIn.insert(maskArr, for: "attention_mask")
            var encOut = InferenceFunction.MutableViews()
            encOut.insert(&outArr, for: "audio_embeds")
            _ = try await encFn.run(inputs: encIn, states: InferenceFunction.MutableViews(), outputViews: encOut)

            outArr.rawView().withUnsafeBytes { ptr, _, strides in
                let src = ptr.assumingMemoryBound(to: Float16.self)
                let s1 = strides[1], s3 = strides[3]
                for tok in 0..<validTokens {
                    var vec = [Float16](repeating: 0, count: hiddenSize)
                    let base = tok * s1
                    for j in 0..<hiddenSize { vec[j] = src[base + j * s3] }
                    allAudioEmbeds.append(vec)
                }
            }
            frameCursor += 800
        }

        // 2. Assemble full prompt embeddings (keep history for block-aligned ANE decode steps)
        let maxAudioTokens = max(1, maxContext - prefixTokenIDs.count - suffixTokenIDs.count - 64)
        if allAudioEmbeds.count > maxAudioTokens {
            allAudioEmbeds = Array(allAudioEmbeds.prefix(maxAudioTokens))
        }
        var allEmbeds = [[Float16]]()
        allEmbeds.reserveCapacity(min(maxContext, prefixTokenIDs.count + allAudioEmbeds.count + suffixTokenIDs.count + maxOutputTokens))
        for id in prefixTokenIDs { allEmbeds.append(embedToken(id)) }
        allEmbeds.append(contentsOf: allAudioEmbeds)
        for id in suffixTokenIDs { allEmbeds.append(embedToken(id)) }

        // 3. Allocate fresh KV cache states for this chunk
        guard case .ndArray(let kDesc)? = ext64.descriptor.stateDescriptor(of: "key_cache"),
              case .ndArray(let vDesc)? = ext64.descriptor.stateDescriptor(of: "value_cache"),
              case .ndArray(let lmInDesc)? = lmHead.descriptor.inputDescriptor(of: "hidden_state"),
              case .ndArray(let lmOutDesc)? = lmHead.descriptor.outputDescriptor(of: "logits") else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 9, userInfo: [
                NSLocalizedDescriptionKey: "Missing decoder state or lm_head descriptors."
            ])
        }
        var kState = NDArray(descriptor: kDesc)
        var vState = NDArray(descriptor: vDesc)
        var lmInArr = NDArray(descriptor: lmInDesc)
        var lmOutArr = NDArray(descriptor: lmOutDesc)

        // Reusable extend_1024_8 buffers for fast decode loop
        guard case .ndArray(let m8Desc)?  = ext8.descriptor.inputDescriptor(of: "causal_mask"),
              case .ndArray(let st8Desc)? = ext8.descriptor.inputDescriptor(of: "in_step"),
              case .ndArray(let p8Desc)?  = ext8.descriptor.inputDescriptor(of: "position_ids"),
              case .ndArray(let i8Desc)?  = ext8.descriptor.inputDescriptor(of: "transformer_input"),
              case .ndArray(let o8Desc)?  = ext8.descriptor.outputDescriptor(of: "hidden_states") else {
            throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 10, userInfo: [
                NSLocalizedDescriptionKey: "Missing extend_1024_8 descriptors."
            ])
        }
        var m8Arr = NDArray(descriptor: m8Desc)
        var st8Arr = NDArray(descriptor: st8Desc)
        var p8Arr = NDArray(descriptor: p8Desc)
        var i8Arr = NDArray(descriptor: i8Desc)
        var o8Arr = NDArray(descriptor: o8Desc)

        let causalMaskSentinel = Float16(-40000.0)

        func runExtendBlock(
            _ fn: InferenceFunction,
            chunkSize: Int,
            alignedStep: Int,
            embeds: ArraySlice<[Float16]>,
            reused8: Bool = false
        ) async throws -> [Float16] {
            var mArr: NDArray
            var stArr: NDArray
            var pArr: NDArray
            var iArr: NDArray
            var oArr: NDArray
            if reused8 {
                mArr = m8Arr; stArr = st8Arr; pArr = p8Arr; iArr = i8Arr; oArr = o8Arr
            } else {
                guard case .ndArray(let md)?  = fn.descriptor.inputDescriptor(of: "causal_mask"),
                      case .ndArray(let std)? = fn.descriptor.inputDescriptor(of: "in_step"),
                      case .ndArray(let pd)?  = fn.descriptor.inputDescriptor(of: "position_ids"),
                      case .ndArray(let id)?  = fn.descriptor.inputDescriptor(of: "transformer_input"),
                      case .ndArray(let od)?  = fn.descriptor.outputDescriptor(of: "hidden_states") else {
                    throw NSError(domain: "LiteClip.Qwen3CoreAI", code: 11, userInfo: [
                        NSLocalizedDescriptionKey: "Missing extend descriptors."
                    ])
                }
                mArr = NDArray(descriptor: md)
                stArr = NDArray(descriptor: std)
                pArr = NDArray(descriptor: pd)
                iArr = NDArray(descriptor: id)
                oArr = NDArray(descriptor: od)
            }

            let validCount = embeds.count
            stArr.mutableRawView().withUnsafeMutableBytes { ptr, _, _ in
                ptr.storeBytes(of: Int32(alignedStep), as: Int32.self)
            }
            pArr.mutableRawView().withUnsafeMutableBytes { ptr, _, strides in
                let dst = ptr.assumingMemoryBound(to: UInt16.self)
                let s1 = strides.count > 1 ? strides[1] : 1
                for q in 0..<chunkSize {
                    dst[q * s1] = UInt16(min(maxContext - 1, alignedStep + q))
                }
            }
            mArr.mutableRawView().withUnsafeMutableBytes { ptr, shape, strides in
                let dst = ptr.assumingMemoryBound(to: Float16.self)
                let ctxLen = shape[1]
                let s1 = strides[1], s3 = strides[3]
                for k in 0..<ctxLen {
                    let row = k * s1
                    for q in 0..<chunkSize {
                        dst[row + q * s3] = causalMaskSentinel
                    }
                }
                for q in 0..<validCount {
                    let upperBound = min(alignedStep + q, ctxLen - 1)
                    let qOff = q * s3
                    for k in 0...upperBound {
                        dst[k * s1 + qOff] = Float16(0.0)
                    }
                }
            }
            iArr.mutableRawView().withUnsafeMutableBytes { ptr, _, strides in
                let dst = ptr.assumingMemoryBound(to: Float16.self)
                let s1 = strides[1], s3 = strides[3]
                for q in 0..<chunkSize {
                    let base = q * s1
                    if q < validCount {
                        let vec = embeds[embeds.startIndex + q]
                        for j in 0..<hiddenSize { dst[base + j * s3] = vec[j] }
                    } else {
                        for j in 0..<hiddenSize { dst[base + j * s3] = Float16(0.0) }
                    }
                }
            }

            var ins = InferenceFunction.Inputs()
            ins.insert(mArr, for: "causal_mask")
            ins.insert(stArr, for: "in_step")
            ins.insert(pArr, for: "position_ids")
            ins.insert(iArr, for: "transformer_input")
            var states = InferenceFunction.MutableViews()
            states.insert(&kState, for: "key_cache")
            states.insert(&vState, for: "value_cache")
            var outs = InferenceFunction.MutableViews()
            outs.insert(&oArr, for: "hidden_states")
            _ = try await fn.run(inputs: ins, states: states, outputViews: outs)

            var lastHidden = [Float16](repeating: 0, count: hiddenSize)
            oArr.rawView().withUnsafeBytes { ptr, _, strides in
                let src = ptr.assumingMemoryBound(to: Float16.self)
                let base = (validCount - 1) * strides[1]
                let s3 = strides[3]
                for j in 0..<hiddenSize { lastHidden[j] = src[base + j * s3] }
            }
            if reused8 {
                m8Arr = mArr; st8Arr = stArr; p8Arr = pArr; i8Arr = iArr; o8Arr = oArr
            }
            return lastHidden
        }

        func argmaxLMHead(_ h: [Float16]) async throws -> Int {
            lmInArr.mutableRawView().withUnsafeMutableBytes { ptr, _, strides in
                let dst = ptr.assumingMemoryBound(to: Float16.self)
                let s1 = strides[1]
                for j in 0..<hiddenSize { dst[j * s1] = h[j] }
            }
            var ins = InferenceFunction.Inputs()
            ins.insert(lmInArr, for: "hidden_state")
            var outs = InferenceFunction.MutableViews()
            outs.insert(&lmOutArr, for: "logits")
            _ = try await lmHead.run(inputs: ins, states: InferenceFunction.MutableViews(), outputViews: outs)

            var bestID = 0
            var bestVal: Float = -.infinity
            lmOutArr.rawView().withUnsafeBytes { ptr, _, strides in
                let src = ptr.assumingMemoryBound(to: Float16.self)
                let s1 = strides[1]
                for v in 0..<vocabSize {
                    let val = Float(src[v * s1])
                    if val > bestVal {
                        bestVal = val
                        bestID = v
                    }
                }
            }
            return bestID
        }

        // 4. Prefill prompt on ANE with block-aligned steps (64 -> 16 -> 8),
        // matching Apple CoreAI StaticShapeEngine's interleaved KV cache alignment.
        var processed = 0
        var lastHidden = [Float16](repeating: 0, count: hiddenSize)
        while processed < allEmbeds.count {
            try Task.checkCancellation()
            let rem = allEmbeds.count - processed
            if rem >= 64 && processed % 64 == 0 {
                lastHidden = try await runExtendBlock(
                    ext64, chunkSize: 64, alignedStep: processed,
                    embeds: allEmbeds[processed..<(processed + 64)]
                )
                processed += 64
            } else if rem >= 16 && processed % 16 == 0 {
                lastHidden = try await runExtendBlock(
                    ext16, chunkSize: 16, alignedStep: processed,
                    embeds: allEmbeds[processed..<(processed + 16)]
                )
                processed += 16
            } else {
                let aligned = (processed / 8) * 8
                let end = min(aligned + 8, allEmbeds.count)
                lastHidden = try await runExtendBlock(
                    ext8, chunkSize: 8, alignedStep: aligned,
                    embeds: allEmbeds[aligned..<end],
                    reused8: true
                )
                processed = end
            }
        }

        // 5. Greedy autoregressive decode on ANE (aligned 8-token KV blocks)
        var generated = [Int]()
        let tokenCap = min(maxOutputTokens, maxContext - processed - 1)
        var nextTok = try await argmaxLMHead(lastHidden)
        while !eosTokenIDs.contains(nextTok) && generated.count < tokenCap && processed < maxContext - 1 {
            try Task.checkCancellation()
            generated.append(nextTok)
            allEmbeds.append(embedToken(nextTok))
            let aligned = (processed / 8) * 8
            let end = allEmbeds.count
            lastHidden = try await runExtendBlock(
                ext8, chunkSize: 8, alignedStep: aligned,
                embeds: allEmbeds[aligned..<end],
                reused8: true
            )
            processed = end
            nextTok = try await argmaxLMHead(lastHidden)
        }

        let rawText = decodeTokens(generated)
        return Qwen3ASREngine.parseQwen3ASROutput(rawText)
    }
}
#endif
