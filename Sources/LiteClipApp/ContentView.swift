import LiteClipCore
import SwiftUI

struct ContentView: View {
    @ObservedObject var vm: LiteClipViewModel
    @State private var leftTab: LeftTab = .clips

    enum LeftTab: String, CaseIterable {
        case clips = "Viral Clips"
        case transcript = "Transcript"
    }

    var body: some View {
        ZStack {
            LinearGradient(
                colors: [Color(red: 0.06, green: 0.07, blue: 0.09), Color(red: 0.04, green: 0.05, blue: 0.07)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            .ignoresSafeArea()

            VStack(spacing: 0) {
                topToolbar
                Divider().overlay(Color.white.opacity(0.08))

                if vm.sourceVideoURL == nil {
                    DropZoneView(vm: vm)
                } else {
                    studioWorkspace
                }
            }
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $vm.showSettingsSheet) {
            SettingsView(vm: vm)
        }
    }

    // MARK: - Top Studio Toolbar

    private var topToolbar: some View {
        HStack(spacing: 12) {
            HStack(spacing: 8) {
                LiteClipLogoView(size: 24)
                Text("LiteClip")
                    .font(.system(size: 15, weight: .black, design: .rounded))
                    .foregroundColor(.white)
            }

            if let url = vm.sourceVideoURL {
                Divider().frame(height: 18)
                HStack(spacing: 6) {
                    Image(systemName: "film")
                        .foregroundColor(.white.opacity(0.55))
                    Text(url.lastPathComponent)
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundColor(.white.opacity(0.9))
                        .lineLimit(1)
                    if let meta = vm.videoMetadata {
                        Text("· \(meta.formattedDuration) · \(meta.formattedResolution)")
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundColor(.white.opacity(0.45))
                    }
                }
            }

            Spacer()

            if vm.sourceVideoURL != nil {
                if vm.isRunning {
                    Button(action: { vm.cancelPipeline() }) {
                        Label("Stop", systemImage: "stop.fill")
                            .font(.system(size: 12, weight: .bold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Color.red.opacity(0.85))
                            .foregroundColor(.white)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                } else {
                    Button(action: { vm.startFullPipeline() }) {
                        Label(vm.clips.isEmpty ? "Generate Shorts" : "Regenerate Shorts", systemImage: "sparkles")
                            .font(.system(size: 12, weight: .bold))
                            .padding(.horizontal, 14)
                            .padding(.vertical, 6)
                            .background(Color(red: 0.24, green: 0.96, blue: 0.49))
                            .foregroundColor(.black)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }

                Button(action: { vm.openOutputFolder() }) {
                    Label("Outputs", systemImage: "folder")
                        .font(.system(size: 12, weight: .semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.white.opacity(0.08))
                        .foregroundColor(.white.opacity(0.9))
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)

                Button(action: { vm.resetProject() }) {
                    Label("New Video", systemImage: "plus")
                        .font(.system(size: 12, weight: .semibold))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 6)
                        .background(Color.white.opacity(0.08))
                        .foregroundColor(.white.opacity(0.9))
                        .clipShape(Capsule())
                }
                .buttonStyle(.plain)
            }

            Button(action: { vm.showSettingsSheet = true }) {
                Label("LiteRT Models", systemImage: "cpu")
                    .font(.system(size: 12, weight: .semibold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.white.opacity(0.08))
                    .foregroundColor(.white.opacity(0.9))
                    .clipShape(Capsule())
            }
            .buttonStyle(.plain)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 11)
        .background(Color.black.opacity(0.35))
    }

    // MARK: - 3-Pane LiteClip Studio

    private var studioWorkspace: some View {
        HSplitView {
            leftSidebar
                .frame(minWidth: 290, idealWidth: 320, maxWidth: 380)

            centerPreviewStage
                .frame(minWidth: 380, maxWidth: .infinity)

            rightInspector
                .frame(minWidth: 300, idealWidth: 340, maxWidth: 420)
        }
    }

    // MARK: - Left Sidebar (Viral Clips + Full Transcript)

    private var leftSidebar: some View {
        VStack(spacing: 0) {
            Picker("", selection: $leftTab) {
                ForEach(LeftTab.allCases, id: \.self) { tab in
                    Text(tab.rawValue).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .padding(12)

            if vm.isRunning {
                pipelineProgressBanner
                    .padding(.horizontal, 12)
                    .padding(.bottom, 10)
            } else if let err = vm.errorMessage {
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundColor(.orange)
                    Text(err).font(.caption).foregroundColor(.orange).lineLimit(3)
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.orange.opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .padding(.horizontal, 12)
                .padding(.bottom, 10)
            }

            Divider().overlay(Color.white.opacity(0.08))

            if leftTab == .clips {
                if vm.clips.isEmpty {
                    VStack(spacing: 12) {
                        Spacer()
                        Image(systemName: vm.isRunning ? "brain.head.profile" : "wand.and.stars")
                            .font(.system(size: 32))
                            .foregroundColor(.white.opacity(0.35))
                        Text(vm.isRunning ? "Analyzing your video on-device..." : "No clips generated yet")
                            .font(.subheadline.weight(.semibold))
                            .foregroundColor(.white.opacity(0.65))
                        Text("Qwen3-ASR 0.6B (Metal GPU) -> \(vm.config.llmModel.shortName) (Metal GPU) -> RF-DETR (ANE)")
                            .font(.caption)
                            .foregroundColor(.white.opacity(0.4))
                            .multilineTextAlignment(.center)
                        Spacer()
                    }
                    .padding(20)
                } else {
                    ScrollView {
                        LazyVStack(spacing: 10) {
                            ForEach(vm.clips) { clip in
                                ClipCardView(
                                    clip: clip,
                                    isSelected: vm.selectedClip?.id == clip.id,
                                    onSelect: { vm.selectedClipID = clip.id }
                                )
                            }
                        }
                        .padding(12)
                    }
                }
            } else {
                transcriptListView
            }
        }
        .background(Color.black.opacity(0.22))
    }

    private var pipelineProgressBanner: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                ProgressView()
                    .controlSize(.small)
                Text(vm.progress.stage.rawValue)
                    .font(.system(size: 12, weight: .bold))
                    .foregroundColor(.white)
                Spacer()
                if let backend = vm.progress.activeBackend {
                    Text(backend.badgeLabel)
                        .font(.system(size: 10, weight: .heavy, design: .rounded))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(Color(red: 0.24, green: 0.96, blue: 0.49).opacity(0.18))
                        .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                        .clipShape(Capsule())
                }
            }
            ProgressView(value: vm.progress.fraction)
                .tint(Color(red: 0.24, green: 0.96, blue: 0.49))
            Text(vm.progress.message)
                .font(.system(size: 11))
                .foregroundColor(.white.opacity(0.68))
                .lineLimit(2)
        }
        .padding(12)
        .background(Color.white.opacity(0.06))
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
    }

    private var transcriptListView: some View {
        Group {
            if let tr = vm.transcript, !tr.segments.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("\(tr.segments.count) segments")
                            Spacer()
                            Text(String(format: "%.1fx RT (%@)", tr.realTimeFactor, tr.backend.badgeLabel))
                        }
                        .font(.caption.monospaced())
                        .foregroundColor(.white.opacity(0.45))
                        .padding(.bottom, 4)

                        ForEach(tr.segments) { seg in
                            VStack(alignment: .leading, spacing: 3) {
                                Text("\(SRTFormatter.formatShortTimestamp(seg.startTime)) - \(SRTFormatter.formatShortTimestamp(seg.endTime))")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(Color(red: 0.16, green: 0.80, blue: 0.98))
                                Text(seg.text)
                                    .font(.system(size: 12))
                                    .foregroundColor(.white.opacity(0.88))
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Color.white.opacity(0.04))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                    .padding(12)
                }
            } else {
                VStack {
                    Spacer()
                    Text("Transcript appears here after Qwen3-ASR completes.")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.45))
                    Spacer()
                }
            }
        }
    }

    // MARK: - Center Stage (9:16 Vertical Phone Preview)

    private var centerPreviewStage: some View {
        VStack {
            if let clip = vm.selectedClip {
                ShortPreviewPlayer(
                    clip: clip,
                    sourceVideoURL: vm.playableVideoURL ?? vm.sourceVideoURL,
                    subtitleStyle: vm.config.subtitleStyle,
                    aspectRatio: vm.config.aspectRatio
                )
                .padding(24)
            } else {
                VStack(spacing: 16) {
                    ZStack {
                        RoundedRectangle(cornerRadius: 24, style: .continuous)
                            .fill(Color.white.opacity(0.04))
                            .overlay(
                                RoundedRectangle(cornerRadius: 24, style: .continuous)
                                    .stroke(Color.white.opacity(0.1), lineWidth: 1.5)
                            )
                            .aspectRatio(9.0 / 16.0, contentMode: .fit)
                            .frame(maxHeight: 480)

                        VStack(spacing: 12) {
                            if vm.isRunning {
                                ProgressView()
                                    .scaleEffect(1.3)
                                Text(vm.progress.stage.rawValue)
                                    .font(.headline)
                                    .foregroundColor(.white)
                                Text(vm.progress.message)
                                    .font(.caption)
                                    .foregroundColor(.white.opacity(0.6))
                                    .multilineTextAlignment(.center)
                                    .padding(.horizontal, 24)
                            } else {
                                Image(systemName: "play.rectangle.on.rectangle")
                                    .font(.system(size: 38))
                                    .foregroundColor(.white.opacity(0.3))
                                Text("Your 9:16 Short Preview")
                                    .font(.headline)
                                    .foregroundColor(.white.opacity(0.65))
                            }
                        }
                    }
                }
                .padding(24)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Right Inspector (AI Insights, Caption Styles, Trim & Export)

    private var rightInspector: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                if let clip = vm.selectedClip {
                    // AI Insight Card
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Label("\(vm.config.llmModel.shortName) Virality Analysis", systemImage: "sparkles")
                                .font(.system(size: 12, weight: .bold))
                                .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                            Spacer()
                            Text(vm.lastGemmaBackend.badgeLabel)
                                .font(.system(size: 10, weight: .heavy, design: .rounded))
                                .padding(.horizontal, 7)
                                .padding(.vertical, 2)
                                .background(Color(red: 0.24, green: 0.96, blue: 0.49).opacity(0.16))
                                .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                                .clipShape(Capsule())
                        }

                        Text(clip.title)
                            .font(.system(size: 15, weight: .bold))
                            .foregroundColor(.white)

                        Text(clip.reason)
                            .font(.system(size: 12))
                            .foregroundColor(.white.opacity(0.75))

                        if !clip.highlightKeywords.isEmpty {
                            HStack(spacing: 6) {
                                ForEach(clip.highlightKeywords.prefix(5), id: \.self) { kw in
                                    Text(kw)
                                        .font(.system(size: 10.5, weight: .bold))
                                        .padding(.horizontal, 8)
                                        .padding(.vertical, 3)
                                        .background(Color(red: 1.0, green: 0.84, blue: 0.04).opacity(0.18))
                                        .foregroundColor(Color(red: 1.0, green: 0.84, blue: 0.04))
                                        .clipShape(Capsule())
                                }
                            }
                            .padding(.top, 2)
                        }
                    }
                    .padding(14)
                    .background(Color.white.opacity(0.05))
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))

                    // Dynamic Subtitle Style Picker
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Dynamic Subtitle Style")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.white.opacity(0.85))

                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                            ForEach(SubtitleStyle.allCases) { st in
                                Button(action: {
                                    vm.config.subtitleStyle = st
                                    if let idx = vm.selectedClipIndex {
                                        vm.clips[idx].exportedVideoPath = nil
                                    }
                                }) {
                                    VStack(alignment: .leading, spacing: 4) {
                                        Text(st.displayName)
                                            .font(.system(size: 12, weight: .bold))
                                            .foregroundColor(.white)
                                        Text(st.uppercase ? "BOLD POP" : "Clean Flow")
                                            .font(.system(size: 10, weight: .heavy, design: .rounded))
                                            .foregroundColor(styleSwatchColor(st))
                                    }
                                    .padding(10)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .background(vm.config.subtitleStyle == st ? styleSwatchColor(st).opacity(0.16) : Color.white.opacity(0.045))
                                    .clipShape(RoundedRectangle(cornerRadius: 10))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 10)
                                            .stroke(vm.config.subtitleStyle == st ? styleSwatchColor(st) : Color.white.opacity(0.08), lineWidth: 1.2)
                                    )
                                }
                                .buttonStyle(.plain)
                            }
                        }
                    }

                    // Framing & Trim Controls
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Framing & Trim")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.white.opacity(0.85))

                        Picker("Aspect Ratio", selection: $vm.config.aspectRatio) {
                            ForEach(AspectRatioPreset.allCases) { preset in
                                Text(preset.displayName).tag(preset)
                            }
                        }

                        Toggle("AI Active-Speaker Reframe (RF-DETR ANE)", isOn: $vm.config.enableAutoReframe)
                            .font(.system(size: 12))

                        Picker("Next Run Length", selection: $vm.config.lengthPreset) {
                            ForEach(ClipLengthPreset.allCases) { preset in
                                Text(preset.displayName).tag(preset)
                            }
                        }
                        .font(.system(size: 12))

                        HStack {
                            VStack(alignment: .leading, spacing: 4) {
                                Text("Start \(SRTFormatter.formatShortTimestamp(clip.startTime))")
                                    .font(.caption.monospaced())
                                    .foregroundColor(.white.opacity(0.75))
                                HStack(spacing: 4) {
                                    Button("-0.5s") { vm.adjustSelectedClip(startDelta: -0.5) }
                                    Button("+0.5s") { vm.adjustSelectedClip(startDelta: 0.5) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                            Spacer()
                            VStack(alignment: .trailing, spacing: 4) {
                                Text("End \(SRTFormatter.formatShortTimestamp(clip.endTime))")
                                    .font(.caption.monospaced())
                                    .foregroundColor(.white.opacity(0.75))
                                HStack(spacing: 4) {
                                    Button("-0.5s") { vm.adjustSelectedClip(endDelta: -0.5) }
                                    Button("+0.5s") { vm.adjustSelectedClip(endDelta: 0.5) }
                                }
                                .buttonStyle(.bordered)
                                .controlSize(.small)
                            }
                        }
                    }
                    .padding(14)
                    .background(Color.white.opacity(0.05))
                    .clipShape(RoundedRectangle(cornerRadius: 14))

                    // Export Actions
                    VStack(spacing: 8) {
                        if vm.isExportingSingle {
                            ProgressView(value: vm.singleExportProgress)
                                .tint(Color(red: 0.24, green: 0.96, blue: 0.49))
                            Text(vm.singleExportMessage)
                                .font(.caption)
                                .foregroundColor(.white.opacity(0.7))
                        }

                        Button(action: { vm.reExportSelectedClip() }) {
                            Label(
                                clip.exportedVideoPath == nil ? "Render Short (.mp4 + .srt)" : "Re-Render with Current Style",
                                systemImage: "film.fill"
                            )
                            .font(.system(size: 13, weight: .bold))
                            .frame(maxWidth: .infinity)
                            .padding(.vertical, 10)
                            .background(Color(red: 0.24, green: 0.96, blue: 0.49))
                            .foregroundColor(.black)
                            .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
                        }
                        .buttonStyle(.plain)
                        .disabled(vm.isExportingSingle || vm.isRunning)

                        if let mp4Path = clip.exportedVideoPath {
                            HStack(spacing: 8) {
                                Button(action: { vm.revealFileInFinder(mp4Path) }) {
                                    Label("Reveal .mp4", systemImage: "magnifyingglass")
                                        .font(.system(size: 12, weight: .semibold))
                                        .frame(maxWidth: .infinity)
                                        .padding(.vertical, 7)
                                        .background(Color.white.opacity(0.09))
                                        .foregroundColor(.white)
                                        .clipShape(RoundedRectangle(cornerRadius: 9))
                                }
                                .buttonStyle(.plain)

                                if let srtPath = clip.exportedSRTPath {
                                    Button(action: { vm.revealFileInFinder(srtPath) }) {
                                        Label("Reveal .srt", systemImage: "captions.bubble")
                                            .font(.system(size: 12, weight: .semibold))
                                            .frame(maxWidth: .infinity)
                                            .padding(.vertical, 7)
                                            .background(Color.white.opacity(0.09))
                                            .foregroundColor(.white)
                                            .clipShape(RoundedRectangle(cornerRadius: 9))
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                        }
                    }

                    // Inline Caption Editor
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Clip Captions (\(clip.segments.count) lines)")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundColor(.white.opacity(0.85))

                        ForEach(clip.segments) { seg in
                            VStack(alignment: .leading, spacing: 3) {
                                Text("\(SRTFormatter.formatShortTimestamp(seg.startTime)) - \(SRTFormatter.formatShortTimestamp(seg.endTime))")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundColor(.white.opacity(0.45))
                                TextField(
                                    "Caption text",
                                    text: Binding(
                                        get: { seg.text },
                                        set: { vm.updateSegmentText(segmentID: seg.id, newText: $0) }
                                    ),
                                    axis: .vertical
                                )
                                .textFieldStyle(.plain)
                                .font(.system(size: 12))
                                .foregroundColor(.white)
                                .padding(7)
                                .background(Color.white.opacity(0.05))
                                .clipShape(RoundedRectangle(cornerRadius: 7))
                            }
                        }
                    }
                } else {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("Pipeline Configuration")
                            .font(.headline)
                            .foregroundColor(.white)
                        Stepper("Max Viral Clips: \(vm.config.maxClips)", value: $vm.config.maxClips, in: 1...4)
                        Picker("Clip Length", selection: $vm.config.lengthPreset) {
                            ForEach(ClipLengthPreset.allCases) { preset in
                                Text(preset.displayName).tag(preset)
                            }
                        }
                        HStack {
                            Text("Clip LLM")
                                .font(.system(size: 12))
                                .foregroundColor(.white.opacity(0.75))
                            Spacer()
                            Text(vm.config.llmModel.displayName)
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundColor(.white)
                        }
                        Toggle("AI Active-Speaker Reframe", isOn: $vm.config.enableAutoReframe)
                    }
                    .padding(14)
                    .background(Color.white.opacity(0.05))
                    .clipShape(RoundedRectangle(cornerRadius: 14))
                }
            }
            .padding(16)
        }
        .background(Color.black.opacity(0.22))
    }

    private func styleSwatchColor(_ st: SubtitleStyle) -> Color {
        switch st {
        case .viralPop: return Color(red: 0.24, green: 0.96, blue: 0.49)
        case .karaokePill: return Color(red: 0.62, green: 0.40, blue: 1.0)
        case .neonGlow: return Color(red: 0.18, green: 0.92, blue: 1.0)
        case .minimalClean: return Color(red: 0.98, green: 0.80, blue: 0.08)
        }
    }
}
