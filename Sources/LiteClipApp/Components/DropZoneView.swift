import LiteClipCore
import SwiftUI
import UniformTypeIdentifiers

struct DropZoneView: View {
    @ObservedObject var vm: LiteClipViewModel
    @State private var isTargeted = false

    var body: some View {
        VStack(spacing: 28) {
            Spacer(minLength: 12)

            // Hero Header
            VStack(spacing: 12) {
                HStack(spacing: 12) {
                    LiteClipLogoView(size: 52)
                    Text("LiteClip")
                        .font(.system(size: 36, weight: .black, design: .rounded))
                        .foregroundColor(.white)
                }

                Text("Drop a long video. Automatically get viral 9:16 Shorts with dynamic subtitles - 100% on-device via LiteRT.")
                    .font(.system(size: 14, weight: .medium))
                    .foregroundColor(.white.opacity(0.68))
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 580)
            }

            // Hardware Stack Pills
            HStack(spacing: 10) {
                Button(action: { vm.showSettingsSheet = true }) {
                    hardwarePill(
                        icon: "cpu.fill",
                        title: vm.config.llmModel.shortName,
                        subtitle: "Viral Clips",
                        backend: vm.config.llmModel.preferredBackend.badgeLabel,
                        accent: Color(red: 0.68, green: 0.46, blue: 0.99)
                    )
                }
                .buttonStyle(.plain)
                hardwarePill(
                    icon: "waveform",
                    title: "Qwen3-ASR 0.6B",
                    subtitle: "Speech-to-Text",
                    backend: "Metal GPU",
                    accent: Color(red: 0.24, green: 0.96, blue: 0.49)
                )
                hardwarePill(
                    icon: "viewfinder",
                    title: "RF-DETR Nano",
                    subtitle: "Auto-Reframe",
                    backend: ModelRegistry.supportsAppleCoreAIANE ? "ANE" : "Metal GPU",
                    accent: Color(red: 0.16, green: 0.80, blue: 0.98)
                )
            }

            // Main Drag & Drop Target
            ZStack {
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: isTargeted
                                ? [Color(red: 0.14, green: 0.30, blue: 0.22), Color(red: 0.08, green: 0.16, blue: 0.22)]
                                : [Color.white.opacity(0.05), Color.white.opacity(0.025)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 24, style: .continuous)
                            .strokeBorder(
                                isTargeted ? Color(red: 0.24, green: 0.96, blue: 0.49) : Color.white.opacity(0.16),
                                style: StrokeStyle(lineWidth: isTargeted ? 2.5 : 1.5, dash: [10, 8])
                            )
                    )

                VStack(spacing: 16) {
                    ZStack {
                        Circle()
                            .fill(Color(red: 0.24, green: 0.96, blue: 0.49).opacity(0.14))
                            .frame(width: 74, height: 74)
                        Image(systemName: isTargeted ? "arrow.down.doc.fill" : "film.stack.fill")
                            .font(.system(size: 30, weight: .semibold))
                            .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                    }

                    VStack(spacing: 5) {
                        Text(isTargeted ? "Release to Generate Viral Shorts" : "Drop a Long Video Here")
                            .font(.system(size: 19, weight: .bold, design: .rounded))
                            .foregroundColor(.white)
                        Text("Supports MP4, MOV, M4V, MKV, WebM · Podcasts, Talks, Interviews & Tutorials")
                            .font(.system(size: 12.5))
                            .foregroundColor(.white.opacity(0.55))
                    }

                    Button(action: { vm.openVideoPanel() }) {
                        Label("Choose Video File...", systemImage: "folder.badge.plus")
                            .font(.system(size: 13.5, weight: .semibold))
                            .padding(.horizontal, 20)
                            .padding(.vertical, 10)
                            .background(Color(red: 0.24, green: 0.96, blue: 0.49))
                            .foregroundColor(.black)
                            .clipShape(Capsule())
                    }
                    .buttonStyle(.plain)
                }
                .padding(32)
            }
            .frame(maxWidth: 660, minHeight: 240, maxHeight: 270)
            .onDrop(of: [.fileURL], isTargeted: $isTargeted) { providers in
                handleDrop(providers: providers)
            }

            // Quick Preset Strip
            VStack(spacing: 12) {
                HStack(spacing: 16) {
                    HStack(spacing: 6) {
                        Text("Clips")
                            .font(.caption.weight(.semibold))
                            .foregroundColor(.white.opacity(0.65))
                        Picker("", selection: $vm.config.maxClips) {
                            ForEach([1, 2, 3, 4], id: \.self) { n in
                                Text("\(n)").tag(n)
                            }
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 124)
                    }

                    HStack(spacing: 6) {
                        Text("Length")
                            .font(.caption.weight(.semibold))
                            .foregroundColor(.white.opacity(0.65))
                        Picker("", selection: $vm.config.lengthPreset) {
                            ForEach(ClipLengthPreset.allCases) { preset in
                                Text(preset.shortLabel).tag(preset)
                            }
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 190)
                    }

                    HStack(spacing: 6) {
                        Text("Captions")
                            .font(.caption.weight(.semibold))
                            .foregroundColor(.white.opacity(0.65))
                        Picker("", selection: $vm.config.subtitleStyle) {
                            ForEach(SubtitleStyle.allCases) { st in
                                Text(st.displayName).tag(st)
                            }
                        }
                        .frame(width: 132)
                    }

                    Toggle("AI 9:16 Reframe", isOn: $vm.config.enableAutoReframe)
                        .toggleStyle(.switch)
                        .font(.caption.weight(.semibold))
                        .foregroundColor(.white.opacity(0.85))
                }

                HStack(spacing: 8) {
                    Image(systemName: "wand.and.stars")
                        .foregroundColor(.white.opacity(0.5))
                    TextField("Optional LLM focus (e.g. 'Pick funny moments or bold AI predictions')", text: $vm.config.customFocusPrompt)
                        .textFieldStyle(.plain)
                        .font(.system(size: 12.5))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 9)
                .background(Color.white.opacity(0.06))
                .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .stroke(Color.white.opacity(0.1), lineWidth: 1)
                )
                .frame(maxWidth: 660)
            }

            if let err = vm.errorMessage {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundColor(.orange)
                    Text(err)
                        .font(.caption)
                        .foregroundColor(.orange)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(Color.orange.opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            Spacer(minLength: 16)
        }
        .padding(.horizontal, 36)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func hardwarePill(icon: String, title: String, subtitle: String, backend: String, accent: Color) -> some View {
        HStack(spacing: 8) {
            Image(systemName: icon)
                .font(.system(size: 13, weight: .bold))
                .foregroundColor(accent)
            VStack(alignment: .leading, spacing: 1) {
                Text(title)
                    .font(.system(size: 11.5, weight: .bold))
                    .foregroundColor(.white)
                Text(subtitle)
                    .font(.system(size: 10))
                    .foregroundColor(.white.opacity(0.55))
            }
            Text(backend)
                .font(.system(size: 10, weight: .heavy, design: .rounded))
                .padding(.horizontal, 7)
                .padding(.vertical, 3)
                .background(accent.opacity(0.18))
                .foregroundColor(accent)
                .clipShape(Capsule())
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(Color.white.opacity(0.05))
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .stroke(Color.white.opacity(0.08), lineWidth: 1)
        )
    }

    private func handleDrop(providers: [NSItemProvider]) -> Bool {
        guard let provider = providers.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) }) else {
            return false
        }
        provider.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
            let url: URL?
            if let data = item as? Data {
                url = URL(dataRepresentation: data, relativeTo: nil)
            } else {
                url = item as? URL
            }
            guard let videoURL = url else { return }
            Task { @MainActor in
                vm.loadVideo(url: videoURL, autoStart: true)
            }
        }
        return true
    }
}
