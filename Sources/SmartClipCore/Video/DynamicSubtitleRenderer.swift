import AppKit
import CoreGraphics
import CoreImage
import CoreText
import Foundation

/// A short 2-5 word visual caption block displayed together on screen,
/// where each word highlights dynamically as it is spoken.
public struct CaptionChunk: Identifiable, Hashable, Sendable {
    public let id: Int
    public let words: [WordTiming]
    public let startTime: TimeInterval
    public let endTime: TimeInterval

    public init(id: Int, words: [WordTiming]) {
        self.id = id
        self.words = words
        self.startTime = words.first?.startTime ?? 0
        self.endTime = words.last?.endTime ?? 0
    }

    public func activeWordIndex(at time: TimeInterval) -> Int {
        guard !words.isEmpty else { return 0 }
        for (i, w) in words.enumerated() {
            if time >= w.startTime && time < w.endTime {
                return i
            }
            if w.startTime > time {
                return max(0, i - 1)
            }
        }
        return words.count - 1
    }
}

/// Renders dynamic word-by-word captions into `CIImage` / `CGImage`
/// with active-word pop, keyword emphasis, and caching for fast hardware video export.
public final class DynamicSubtitleRenderer: @unchecked Sendable {
    public let chunks: [CaptionChunk]
    public let style: SubtitleStyle
    public let renderSize: CGSize
    public let highlightKeywords: Set<String>

    private let lock = NSLock()
    private var cache: [CacheKey: CIImage] = [:]

    private struct CacheKey: Hashable {
        let chunkID: Int
        let activeWordIndex: Int
        let popStep: Int
    }

    public init(
        segments: [TranscriptSegment],
        highlightKeywords: [String],
        style: SubtitleStyle,
        renderSize: CGSize
    ) {
        self.style = style
        self.renderSize = renderSize
        let stopWords: Set<String> = ["the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "was", "not", "its"]
        let expandedKeywords = highlightKeywords
            .flatMap { $0.components(separatedBy: .whitespacesAndNewlines) }
            .map { Self.normalizeWord($0) }
            .filter { $0.count >= 3 && !stopWords.contains($0) }
        self.highlightKeywords = Set(expandedKeywords)
        self.chunks = Self.buildChunks(from: segments, style: style)
    }

    /// Splits clip-relative segments into punchy viral caption chunks (2-5 words each).
    public static func buildChunks(
        from segments: [TranscriptSegment],
        style: SubtitleStyle
    ) -> [CaptionChunk] {
        let maxWords = style.maxWordsPerChunk
        let maxChars = (style == .viralPop || style == .neonGlow) ? 26 : 34

        var allWords: [WordTiming] = []
        for seg in segments {
            if !seg.words.isEmpty {
                allWords.append(contentsOf: seg.words)
            } else {
                allWords.append(contentsOf: SRTFormatter.synthesizeWordTimings(
                    text: seg.text,
                    startTime: seg.startTime,
                    endTime: seg.endTime
                ))
            }
        }
        allWords.sort { $0.startTime < $1.startTime }
        guard !allWords.isEmpty else { return [] }

        var chunks: [CaptionChunk] = []
        var buffer: [WordTiming] = []
        var bufferChars = 0

        func flush() {
            guard !buffer.isEmpty else { return }
            chunks.append(CaptionChunk(id: chunks.count, words: buffer))
            buffer.removeAll(keepingCapacity: true)
            bufferChars = 0
        }

        for word in allWords {
            let gap = buffer.last.map { word.startTime - $0.endTime } ?? 0
            let wordLen = word.word.count + 1
            if !buffer.isEmpty && (gap > 0.65 || buffer.count >= maxWords || bufferChars + wordLen > maxChars) {
                flush()
            }
            buffer.append(word)
            bufferChars += wordLen

            // End chunk cleanly on sentence-ending punctuation when we already have >= 2 words
            if buffer.count >= 2, let lastChar = word.word.last, ".!?。！？".contains(lastChar) {
                flush()
            }
        }
        flush()
        return chunks
    }

    /// Returns the active chunk and spoken word index at `relativeTime` (seconds from clip start).
    public func activeState(at relativeTime: TimeInterval) -> (chunk: CaptionChunk, wordIndex: Int, wordAge: TimeInterval)? {
        for chunk in chunks {
            if relativeTime >= chunk.startTime - 0.02 && relativeTime <= chunk.endTime + 0.12 {
                let idx = chunk.activeWordIndex(at: relativeTime)
                let wordAge = max(0, relativeTime - chunk.words[idx].startTime)
                return (chunk, idx, wordAge)
            }
            if chunk.startTime > relativeTime + 0.05 {
                break
            }
        }
        return nil
    }

    /// Returns a cached `CIImage` subtitle overlay (same dimensions as `renderSize`) for compositing.
    public func overlayImage(at relativeTime: TimeInterval) -> CIImage? {
        guard let state = activeState(at: relativeTime) else { return nil }
        // Quantize pop-in animation into 3 fast cached steps (0ms, 50ms, settled >= 100ms)
        let popStep: Int
        if state.wordAge < 0.045 {
            popStep = 0
        } else if state.wordAge < 0.095 {
            popStep = 1
        } else {
            popStep = 2
        }

        let key = CacheKey(chunkID: state.chunk.id, activeWordIndex: state.wordIndex, popStep: popStep)
        lock.lock()
        if let hit = cache[key] {
            lock.unlock()
            return hit
        }
        lock.unlock()

        let popBoost: CGFloat = (popStep == 0) ? 1.15 : ((popStep == 1) ? 1.09 : 1.05)
        guard let cg = renderCGImage(chunk: state.chunk, activeIndex: state.wordIndex, popScale: popBoost) else {
            return nil
        }
        let ci = CIImage(cgImage: cg)

        lock.lock()
        if cache.count > 240 {
            cache.removeAll(keepingCapacity: true)
        }
        cache[key] = ci
        lock.unlock()
        return ci
    }

    private func renderCGImage(
        chunk: CaptionChunk,
        activeIndex: Int,
        popScale: CGFloat
    ) -> CGImage? {
        let width = max(2, Int(renderSize.width.rounded()))
        let height = max(2, Int(renderSize.height.rounded()))
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue

        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            return nil
        }

        ctx.setAllowsAntialiasing(true)
        ctx.setShouldAntialias(true)
        ctx.setAllowsFontSmoothing(true)
        ctx.setShouldSmoothFonts(true)

        let baseFontSize = max(32.0, min(renderSize.width * 0.068, renderSize.height * 0.044))
        let baseFont = makeCaptionFont(size: baseFontSize)
        let spaceWidth = baseFontSize * 0.28
        let maxLineWidth = renderSize.width * 0.84

        // Prepare display strings + visual styling per word
        struct MeasuredWord {
            let text: String
            let isActive: Bool
            let isKeyword: Bool
            let font: NSFont
            let size: CGSize
            let line: CTLine
            let activeColor: NSColor
        }

        var measured: [MeasuredWord] = []
        measured.reserveCapacity(chunk.words.count)

        for (i, timing) in chunk.words.enumerated() {
            let rawText = style.uppercase ? timing.word.uppercased() : timing.word
            let isActive = (i == activeIndex)
            let isKeyword = highlightKeywords.contains(Self.normalizeWord(timing.word))
            let wordScale: CGFloat = (isActive && (style == .viralPop || style == .neonGlow)) ? popScale : 1.0
            let font = makeCaptionFont(size: baseFontSize * wordScale)
            let color = wordFillColor(isActive: isActive, isKeyword: isKeyword)

            let attr: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: color
            ]
            let attributed = NSAttributedString(string: rawText, attributes: attr)
            let ctLine = CTLineCreateWithAttributedString(attributed)
            var ascent: CGFloat = 0
            var descent: CGFloat = 0
            var leading: CGFloat = 0
            let lineW = CGFloat(CTLineGetTypographicBounds(ctLine, &ascent, &descent, &leading))
            measured.append(MeasuredWord(
                text: rawText,
                isActive: isActive,
                isKeyword: isKeyword,
                font: font,
                size: CGSize(width: lineW, height: ascent + descent),
                line: ctLine,
                activeColor: color
            ))
        }

        // Wrap words into 1 or 2 balanced lines
        var lines: [[MeasuredWord]] = []
        var currentLine: [MeasuredWord] = []
        var currentWidth: CGFloat = 0

        for mw in measured {
            let addW = currentLine.isEmpty ? mw.size.width : (spaceWidth + mw.size.width)
            if !currentLine.isEmpty && currentWidth + addW > maxLineWidth {
                lines.append(currentLine)
                currentLine = [mw]
                currentWidth = mw.size.width
            } else {
                currentLine.append(mw)
                currentWidth += addW
            }
        }
        if !currentLine.isEmpty {
            lines.append(currentLine)
        }

        let lineHeight = baseFontSize * 1.32
        let totalBlockHeight = CGFloat(lines.count) * lineHeight
        // Place captions in lower-center viral safe zone (~23% from bottom in CoreGraphics Y-up coords)
        let centerY = renderSize.height * 0.24
        let topBaselineY = centerY + (totalBlockHeight * 0.5) - baseFontSize * 0.85

        // Optional clean container backdrop for Minimal Clean style
        if style == .minimalClean {
            let widestLine = lines.map { line -> CGFloat in
                let w = line.reduce(0) { $0 + $1.size.width }
                return w + CGFloat(max(0, line.count - 1)) * spaceWidth
            }.max() ?? 0
            let padX = baseFontSize * 0.55
            let padY = baseFontSize * 0.32
            let bgRect = CGRect(
                x: (renderSize.width - widestLine) * 0.5 - padX,
                y: centerY - totalBlockHeight * 0.5 - padY,
                width: widestLine + padX * 2,
                height: totalBlockHeight + padY * 2
            )
            let path = CGPath(roundedRect: bgRect, cornerWidth: baseFontSize * 0.35, cornerHeight: baseFontSize * 0.35, transform: nil)
            ctx.saveGState()
            ctx.setFillColor(NSColor(calibratedWhite: 0.04, alpha: 0.72).cgColor)
            ctx.addPath(path)
            ctx.fillPath()
            ctx.restoreGState()
        }

        for (lineIdx, lineWords) in lines.enumerated() {
            let lineTotalW = lineWords.reduce(0) { $0 + $1.size.width }
                + CGFloat(max(0, lineWords.count - 1)) * spaceWidth
            var cursorX = (renderSize.width - lineTotalW) * 0.5
            let baselineY = topBaselineY - CGFloat(lineIdx) * lineHeight

            for mw in lineWords {
                let wordOrigin = CGPoint(x: cursorX, y: baselineY)

                // Draw active word pill for Karaoke Pill style
                if style == .karaokePill && mw.isActive {
                    let pillPadX = baseFontSize * 0.24
                    let pillPadY = baseFontSize * 0.14
                    let pillRect = CGRect(
                        x: wordOrigin.x - pillPadX,
                        y: wordOrigin.y - baseFontSize * 0.24 - pillPadY * 0.4,
                        width: mw.size.width + pillPadX * 2,
                        height: baseFontSize * 1.05 + pillPadY
                    )
                    let pillPath = CGPath(
                        roundedRect: pillRect,
                        cornerWidth: baseFontSize * 0.24,
                        cornerHeight: baseFontSize * 0.24,
                        transform: nil
                    )
                    ctx.saveGState()
                    ctx.setFillColor(NSColor(calibratedRed: 0.49, green: 0.23, blue: 0.93, alpha: 0.96).cgColor)
                    ctx.setShadow(offset: CGSize(width: 0, height: -4), blur: 12, color: NSColor.black.withAlphaComponent(0.45).cgColor)
                    ctx.addPath(pillPath)
                    ctx.fillPath()
                    ctx.restoreGState()
                }

                // Draw bold dark outline + shadow behind text for high-contrast pop readability
                let strokeAttrs: [NSAttributedString.Key: Any] = [
                    .font: mw.font,
                    .strokeColor: NSColor.black,
                    .strokeWidth: strokeWidthForStyle()
                ]
                let strokeLine = CTLineCreateWithAttributedString(NSAttributedString(string: mw.text, attributes: strokeAttrs))

                ctx.saveGState()
                if style == .neonGlow && mw.isActive {
                    ctx.setShadow(
                        offset: .zero,
                        blur: baseFontSize * 0.35,
                        color: NSColor(calibratedRed: 0.13, green: 0.83, blue: 0.93, alpha: 0.95).cgColor
                    )
                } else {
                    ctx.setShadow(
                        offset: CGSize(width: 0, height: -max(3, baseFontSize * 0.08)),
                        blur: max(5, baseFontSize * 0.14),
                        color: NSColor.black.withAlphaComponent(0.82).cgColor
                    )
                }
                ctx.textMatrix = .identity
                ctx.textPosition = wordOrigin
                CTLineDraw(strokeLine, ctx)
                ctx.restoreGState()

                // Draw crisp foreground fill on top of stroke
                ctx.saveGState()
                ctx.textMatrix = .identity
                ctx.textPosition = wordOrigin
                CTLineDraw(mw.line, ctx)
                ctx.restoreGState()

                cursorX += mw.size.width + spaceWidth
            }
        }

        _ = baseFont // keep reference clear
        return ctx.makeImage()
    }

    private func makeCaptionFont(size: CGFloat) -> NSFont {
        // Prefer heavy rounded/display font that handles both Latin & CJK cleanly
        let descriptor = NSFont.systemFont(ofSize: size, weight: .black).fontDescriptor
        if let rounded = descriptor.withDesign(.rounded),
           let font = NSFont(descriptor: rounded, size: size) {
            return font
        }
        return NSFont.systemFont(ofSize: size, weight: .black)
    }

    private func strokeWidthForStyle() -> CGFloat {
        switch style {
        case .viralPop: return 11.0
        case .neonGlow: return 9.0
        case .karaokePill: return 7.0
        case .minimalClean: return 4.0
        }
    }

    private func wordFillColor(isActive: Bool, isKeyword: Bool) -> NSColor {
        switch style {
        case .viralPop:
            if isActive {
                return NSColor(calibratedRed: 0.23, green: 0.98, blue: 0.42, alpha: 1.0) // Electric neon green
            }
            if isKeyword {
                return NSColor(calibratedRed: 1.0, green: 0.84, blue: 0.04, alpha: 1.0) // Punchy gold
            }
            return .white
        case .karaokePill:
            if isActive {
                return .white
            }
            if isKeyword {
                return NSColor(calibratedRed: 1.0, green: 0.90, blue: 0.42, alpha: 1.0)
            }
            return NSColor(calibratedWhite: 0.95, alpha: 0.95)
        case .neonGlow:
            if isActive {
                return NSColor(calibratedRed: 0.18, green: 0.92, blue: 1.0, alpha: 1.0) // Electric cyan
            }
            if isKeyword {
                return NSColor(calibratedRed: 1.0, green: 0.85, blue: 0.20, alpha: 1.0)
            }
            return .white
        case .minimalClean:
            if isActive {
                return NSColor(calibratedRed: 0.98, green: 0.80, blue: 0.08, alpha: 1.0)
            }
            return .white
        }
    }

    public static func normalizeWord(_ raw: String) -> String {
        raw.lowercased().trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
    }
}
