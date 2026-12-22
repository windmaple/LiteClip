import Foundation
import LiteRTLM

struct LLMWorkerRequest: Codable {
    struct PromptPair: Codable {
        let system: String
        let user: String
    }

    let modelPath: String
    let cacheDir: String
    let maxTokens: Int
    let enableMTP: Bool
    let maxOutputTokens: Int
    let prompts: [PromptPair]
}

struct LLMWorkerResponse: Codable {
    let actualMaxTokens: Int
    let replies: [String]
}

@main
struct LiteClipLLMWorker {
    static func main() async {
        do {
            let inputData = FileHandle.standardInput.readDataToEndOfFile()
            let request = try JSONDecoder().decode(LLMWorkerRequest.self, from: inputData)

            let candidates = [request.maxTokens, 8192, 6144, 4096].filter { $0 <= request.maxTokens }
            var tokenLadder: [Int] = []
            for v in candidates where !tokenLadder.contains(v) { tokenLadder.append(v) }
            if tokenLadder.isEmpty { tokenLadder = [request.maxTokens] }

            emitProgress(0.05, "Loading Gemma 4 31B via LiteRT-LM (Metal GPU)...")

            var initializedEngine: Engine?
            var actualMaxTokens = request.maxTokens
            var lastError: Error?

            for candidateTokens in tokenLadder {
                do {
                    let config = try EngineConfig(
                        modelPath: request.modelPath,
                        backend: .gpu,
                        maxNumTokens: candidateTokens,
                        cacheDir: request.cacheDir,
                        speculativeDecodingConfig: request.enableMTP ? SpeculativeDecodingConfig(mode: .on) : nil
                    )
                    let engine = Engine(engineConfig: config)
                    try await engine.initialize()
                    initializedEngine = engine
                    actualMaxTokens = candidateTokens
                    break
                } catch {
                    lastError = error
                    let detail = error.localizedDescription
                    if detail.localizedCaseInsensitiveContains("resource_exhausted")
                        || detail.localizedCaseInsensitiveContains("Not enough GPU memory") {
                        continue
                    }
                    throw error
                }
            }

            guard let engine = initializedEngine else {
                throw lastError ?? WorkerError("LiteRT-LM engine failed to initialize.")
            }

            let sampler = try SamplerConfig(topK: 40, topP: 0.92, temperature: 0.25, seed: 42)
            let thinking = ThinkingConfig(enableThinking: false, thinkingTokenBudget: 0)
            let specConfig = request.enableMTP ? SpeculativeDecodingConfig(mode: .on) : nil

            var replies: [String] = []
            replies.reserveCapacity(request.prompts.count)
            let total = max(1, request.prompts.count)

            for (idx, pair) in request.prompts.enumerated() {
                let frac = 0.20 + 0.75 * (Double(idx) / Double(total))
                emitProgress(frac, "Gemma 4 31B (Metal GPU) analyzing viral moments (section \(idx + 1)/\(total))...")

                let convConfig = ConversationConfig(
                    systemMessage: Message(pair.system, role: .system),
                    samplerConfig: sampler,
                    thinkingConfig: thinking,
                    speculativeDecodingConfig: specConfig
                )
                let conversation = try await engine.createConversation(with: convConfig)
                defer { conversation.close() }

                let reply = try await conversation.sendMessage(
                    Message(pair.user, role: .user),
                    extraContext: ["enable_thinking": false, "reasoning_effort": "off"],
                    maxOutputTokens: request.maxOutputTokens,
                    thinkingConfig: thinking
                )
                replies.append(reply.toString)
            }

            emitProgress(1.0, "Gemma 4 31B analysis complete")
            let response = LLMWorkerResponse(actualMaxTokens: actualMaxTokens, replies: replies)
            let outData = try JSONEncoder().encode(response)
            FileHandle.standardOutput.write(outData)
        } catch {
            fputs("ERROR: \(error.localizedDescription)\n", stderr)
            exit(1)
        }
    }

    private static func emitProgress(_ fraction: Double, _ message: String) {
        let clamped = max(0.0, min(1.0, fraction))
        fputs(String(format: "LITECLIP_PROGRESS %.4f %@\n", clamped, message), stderr)
        fflush(stderr)
    }

    private struct WorkerError: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { message }
    }
}
