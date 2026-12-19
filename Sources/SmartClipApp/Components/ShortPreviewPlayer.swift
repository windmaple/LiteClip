import AVKit
import SmartClipCore
import SwiftUI

/// Native AVPlayerView wrapper with clean no-chrome fill presentation inside the phone frame.
private struct CleanAVPlayerView: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> AVPlayerView {
        let view = AVPlayerView()
        view.controlsStyle = .none
        view.videoGravity = .resizeAspectFill
        view.player = player
        return view
    }

    func updateNSView(_ nsView: AVPlayerView, context: Context) {
        if nsView.player !== player {
            nsView.player = player
        }
    }
}

struct ShortPreviewPlayer: View {
    let clip: ViralClipCandidate
    let sourceVideoURL: URL?
    let subtitleStyle: SubtitleStyle
    let aspectRatio: AspectRatioPreset

    @State private var player = AVPlayer()
    @State private var isPlaying = false
    @State private var currentTime: TimeInterval = 0
    @State private var timeObserver: Any?
    @State private var loadedKey: String = ""

    private var isPlayingRenderedFile: Bool {
        if let path = clip.exportedVideoPath, FileManager.default.fileExists(atPath: path) {
            return true
        }
        return false
    }

    private var activeChunks: [CaptionChunk] {
        DynamicSubtitleRenderer.buildChunks(from: clip.segments, style: subtitleStyle)
    }

    private var keywordSet: Set<String> {
        Set(clip.highlightKeywords.map { DynamicSubtitleRenderer.normalizeWord($0) })
    }

    private var frameAspectRatio: CGFloat {
        switch aspectRatio {
        case .vertical9x16: return 9.0 / 16.0
        case .portrait4x5: return 4.0 / 5.0
        case .square1x1: return 1.0
        case .original: return 16.0 / 9.0
        }
    }

    var body: some View {
        VStack(spacing: 14) {
            // Top Status Strip
            HStack(spacing: 8) {
                if isPlayingRenderedFile {
                    Label("Rendered Short Preview", systemImage: "checkmark.seal.fill")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                } else {
                    Label("Live Draft Preview", systemImage: "eye.fill")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundColor(.orange)
                }

                if let track = clip.cropTrack {
                    Text("Reframe: \(track.backend.badgeLabel) · \(String(format: "%.0fms", track.averageLatencyMs))")
                        .font(.system(size: 10.5, weight: .semibold, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Color(red: 0.16, green: 0.80, blue: 0.98).opacity(0.16))
                        .foregroundColor(Color(red: 0.16, green: 0.80, blue: 0.98))
                        .clipShape(Capsule())
                }
            }

            // Phone Frame
            ZStack {
                CleanAVPlayerView(player: player)
                    .aspectRatio(frameAspectRatio, contentMode: .fit)
                    .clipShape(RoundedRectangle(cornerRadius: 24, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: 24, style: .continuous)
                            .stroke(Color.white.opacity(0.18), lineWidth: 2)
                    )
                    .shadow(color: .black.opacity(0.55), radius: 24, y: 12)
                    .overlay(alignment: .bottom) {
                        // Show live dynamic SwiftUI subtitle overlay only when previewing unexported draft
                        if !isPlayingRenderedFile {
                            liveSubtitleOverlay
                                .padding(.bottom, 56)
                                .padding(.horizontal, 16)
                                .allowsHitTesting(false)
                        }
                    }
                    .onTapGesture {
                        togglePlayPause()
                    }
            }
            .frame(maxHeight: 540)

            // Playback Controls
            VStack(spacing: 8) {
                Slider(
                    value: Binding(
                        get: { min(clip.duration, max(0, currentTime)) },
                        set: { seek(toRelative: $0) }
                    ),
                    in: 0...max(0.5, clip.duration)
                )
                .tint(Color(red: 0.24, green: 0.96, blue: 0.49))
                .frame(maxWidth: 320)

                HStack(spacing: 16) {
                    Text(SRTFormatter.formatShortTimestamp(currentTime))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.white.opacity(0.65))
                        .frame(width: 44, alignment: .trailing)

                    Button(action: { seek(toRelative: 0) }) {
                        Image(systemName: "backward.end.fill")
                            .font(.system(size: 13))
                            .foregroundColor(.white.opacity(0.8))
                    }
                    .buttonStyle(.plain)

                    Button(action: togglePlayPause) {
                        Image(systemName: isPlaying ? "pause.circle.fill" : "play.circle.fill")
                            .font(.system(size: 32))
                            .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                    }
                    .buttonStyle(.plain)

                    Text(SRTFormatter.formatShortTimestamp(clip.duration))
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.white.opacity(0.65))
                        .frame(width: 44, alignment: .leading)
                }
            }
        }
        .onAppear { reloadPlayerIfNeeded() }
        .onChange(of: clip.id) { _, _ in reloadPlayerIfNeeded() }
        .onChange(of: clip.exportedVideoPath) { _, _ in reloadPlayerIfNeeded() }
        .onDisappear { cleanupPlayer() }
    }

    @ViewBuilder
    private var liveSubtitleOverlay: some View {
        if let activeChunk = activeChunks.first(where: { currentTime >= $0.startTime - 0.02 && currentTime <= $0.endTime + 0.12 }) {
            let activeIdx = activeChunk.activeWordIndex(at: currentTime)
            HStack(spacing: 6) {
                ForEach(Array(activeChunk.words.enumerated()), id: \.offset) { idx, word in
                    let label = subtitleStyle.uppercase ? word.word.uppercased() : word.word
                    let isActive = (idx == activeIdx)
                    let isKeyword = keywordSet.contains(DynamicSubtitleRenderer.normalizeWord(word.word))
                    Text(label)
                        .font(.system(size: isActive ? 18 : 16, weight: .black, design: .rounded))
                        .foregroundColor(previewWordColor(isActive: isActive, isKeyword: isKeyword))
                        .padding(.horizontal, subtitleStyle == .karaokePill && isActive ? 7 : 0)
                        .padding(.vertical, subtitleStyle == .karaokePill && isActive ? 2 : 0)
                        .background(
                            subtitleStyle == .karaokePill && isActive
                                ? AnyShapeStyle(Color(red: 0.49, green: 0.23, blue: 0.93))
                                : AnyShapeStyle(Color.clear)
                        )
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .shadow(color: .black, radius: 2, x: 0, y: 2)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 6)
            .background(subtitleStyle == .minimalClean ? Color.black.opacity(0.65) : Color.clear)
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
            .animation(.easeOut(duration: 0.08), value: activeIdx)
        }
    }

    private func previewWordColor(isActive: Bool, isKeyword: Bool) -> Color {
        switch subtitleStyle {
        case .viralPop:
            if isActive { return Color(red: 0.24, green: 0.96, blue: 0.49) }
            if isKeyword { return Color(red: 1.0, green: 0.84, blue: 0.04) }
            return .white
        case .karaokePill:
            return isActive ? .white : (isKeyword ? Color(red: 1.0, green: 0.90, blue: 0.42) : .white.opacity(0.95))
        case .neonGlow:
            if isActive { return Color(red: 0.18, green: 0.92, blue: 1.0) }
            if isKeyword { return Color(red: 1.0, green: 0.85, blue: 0.2) }
            return .white
        case .minimalClean:
            return isActive ? Color(red: 0.98, green: 0.80, blue: 0.08) : .white
        }
    }

    private func reloadPlayerIfNeeded() {
        let targetURL: URL?
        if let exported = clip.exportedVideoPath, FileManager.default.fileExists(atPath: exported) {
            targetURL = URL(fileURLWithPath: exported)
        } else {
            targetURL = sourceVideoURL
        }
        guard let url = targetURL else { return }
        let key = "\(clip.id.uuidString)|\(url.path)|\(clip.startTime)|\(clip.endTime)"
        guard key != loadedKey else { return }
        loadedKey = key

        cleanupObserver()
        player.pause()
        isPlaying = false

        let item = AVPlayerItem(url: url)
        player.replaceCurrentItem(with: item)
        currentTime = 0

        if !isPlayingRenderedFile {
            let startCM = CMTime(seconds: clip.startTime, preferredTimescale: 600)
            player.seek(to: startCM, toleranceBefore: .zero, toleranceAfter: .zero)
        }

        let interval = CMTime(seconds: 0.05, preferredTimescale: 600)
        timeObserver = player.addPeriodicTimeObserver(forInterval: interval, queue: .main) { time in
            let sec = CMTimeGetSeconds(time)
            guard sec.isFinite else { return }
            if isPlayingRenderedFile {
                currentTime = max(0, min(clip.duration, sec))
                if sec >= clip.duration - 0.08 && isPlaying {
                    player.seek(to: .zero)
                    player.play()
                }
            } else {
                let rel = sec - clip.startTime
                currentTime = max(0, min(clip.duration, rel))
                if sec >= clip.endTime - 0.05 && isPlaying {
                    player.seek(to: CMTime(seconds: clip.startTime, preferredTimescale: 600))
                    player.play()
                }
            }
        }
    }

    private func togglePlayPause() {
        if isPlaying {
            player.pause()
            isPlaying = false
        } else {
            if currentTime >= clip.duration - 0.1 {
                seek(toRelative: 0)
            }
            player.play()
            isPlaying = true
        }
    }

    private func seek(toRelative rel: TimeInterval) {
        let clamped = max(0, min(clip.duration, rel))
        currentTime = clamped
        let targetSec = isPlayingRenderedFile ? clamped : (clip.startTime + clamped)
        let cm = CMTime(seconds: targetSec, preferredTimescale: 600)
        player.seek(to: cm, toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func cleanupObserver() {
        if let obs = timeObserver {
            player.removeTimeObserver(obs)
            timeObserver = nil
        }
    }

    private func cleanupPlayer() {
        cleanupObserver()
        player.pause()
        isPlaying = false
    }
}
