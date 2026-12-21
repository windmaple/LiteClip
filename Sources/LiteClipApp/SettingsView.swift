import LiteClipCore
import SwiftUI

struct SettingsView: View {
    @ObservedObject var vm: LiteClipViewModel
    @Environment(\.dismiss) private var dismiss

    @State private var pendingRemovalSpec: LiteClipModelSpec?
    @State private var confirmRemoveAll = false

    private var formattedTotalStorage: String {
        ByteCountFormatter.string(fromByteCount: vm.totalOwnedStorageBytes, countStyle: .file)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("On-Device Models")
                        .font(.title3.bold())
                        .foregroundColor(.white)
                    Text("100% local on Apple Silicon: Gemma 4 26B-A4B / 31B (Metal GPU), Qwen3-ASR 0.6B (ANE), and RF-DETR Nano (ANE).")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.6))
                }
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }

            // Active LLM Picker & Hardware Status
            HStack(spacing: 12) {
                Label(
                    ModelRegistry.supportsAppleCoreAIANE
                        ? "Apple Core AI ANE: Available (macOS \(ProcessInfo.processInfo.operatingSystemVersion.majorVersion)+)"
                        : "Apple Core AI ANE: Unavailable (macOS 27+ required for ANE)",
                    systemImage: ModelRegistry.supportsAppleCoreAIANE ? "checkmark.circle.fill" : "info.circle.fill"
                )
                .font(.caption.weight(.semibold))
                .foregroundColor(ModelRegistry.supportsAppleCoreAIANE ? Color(red: 0.24, green: 0.96, blue: 0.49) : .orange)

                Spacer()

                Picker("Clip LLM", selection: $vm.config.llmModel) {
                    ForEach(ClipLLMOption.allCases) { opt in
                        Text(opt.displayName).tag(opt)
                    }
                }
                .frame(width: 265)
            }
            .padding(10)
            .background(Color.white.opacity(0.05))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            // Local Storage Bar & Bulk Removal
            HStack(spacing: 10) {
                Label("LiteClip local storage: \(formattedTotalStorage)", systemImage: "internaldrive")
                    .font(.caption.weight(.semibold))
                    .foregroundColor(.white.opacity(0.85))
                Spacer()
                Button("Open Folder") {
                    vm.openModelsFolder()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)

                Button(role: .destructive) {
                    confirmRemoveAll = true
                } label: {
                    Label("Remove All", systemImage: "trash")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(vm.totalOwnedStorageBytes == 0 || vm.isRunning || vm.isDownloadingModels)
            }
            .padding(10)
            .background(Color.white.opacity(0.04))
            .clipShape(RoundedRectangle(cornerRadius: 10))

            if let banner = vm.modelStatusBanner {
                HStack(spacing: 6) {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
                    Text(banner)
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.85))
                    Spacer()
                    Button { vm.modelStatusBanner = nil } label: {
                        Image(systemName: "xmark").font(.caption2)
                    }
                    .buttonStyle(.plain)
                    .foregroundColor(.white.opacity(0.5))
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 7)
                .background(Color(red: 0.24, green: 0.96, blue: 0.49).opacity(0.12))
                .clipShape(RoundedRectangle(cornerRadius: 8))
            }

            if vm.isDownloadingModels {
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: vm.modelDownloadProgress)
                        .tint(Color(red: 0.24, green: 0.96, blue: 0.49))
                    Text(vm.modelDownloadMessage)
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.75))
                }
                .padding(10)
                .background(Color.white.opacity(0.06))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }

            ScrollView {
                VStack(spacing: 10) {
                    ForEach(LiteClipModelSpec.allSpecs) { spec in
                        modelRow(spec)
                    }
                }
            }
        }
        .padding(20)
        .frame(width: 720, height: 530)
        .background(Color(red: 0.08, green: 0.09, blue: 0.12))
        .preferredColorScheme(.dark)
        .onAppear { vm.refreshModelCacheStatus() }
        .alert(
            "Remove \(pendingRemovalSpec?.displayName ?? "Model")?",
            isPresented: Binding(
                get: { pendingRemovalSpec != nil },
                set: { if !$0 { pendingRemovalSpec = nil } }
            ),
            presenting: pendingRemovalSpec
        ) { spec in
            Button("Remove", role: .destructive) {
                vm.removeModel(spec)
                pendingRemovalSpec = nil
            }
            Button("Cancel", role: .cancel) {
                pendingRemovalSpec = nil
            }
        } message: { spec in
            let bytes = vm.modelCacheLocations[spec.id]?.liteClipOwnedBytes ?? spec.estimatedBytes
            let sizeStr = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
            Text("This deletes the downloaded model weights and compiled cache from LiteClip (\(sizeStr)). You can re-download it anytime.")
        }
        .alert("Remove all LiteClip downloaded models?", isPresented: $confirmRemoveAll) {
            Button("Remove All (\(formattedTotalStorage))", role: .destructive) {
                vm.removeAllOwnedModels()
            }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Deletes all model weights and compiled caches stored inside LiteClip's cache directory. Models shared from other apps will not be deleted.")
        }
    }

    private func modelRow(_ spec: LiteClipModelSpec) -> some View {
        let loc = vm.modelCacheLocations[spec.id] ?? .notDownloaded
        let isSelectedLLM = (spec.id == vm.config.llmModel.rawValue)
        let accent: Color = spec.preferredBackend == .ane
            ? Color(red: 0.24, green: 0.96, blue: 0.49)
            : Color(red: 0.68, green: 0.46, blue: 0.99)

        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 7) {
                    Text(spec.displayName)
                        .font(.system(size: 13, weight: .bold))
                        .foregroundColor(.white)
                    Text(spec.preferredBackend.badgeLabel)
                        .font(.system(size: 10, weight: .heavy, design: .rounded))
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(accent.opacity(0.18))
                        .foregroundColor(accent)
                        .clipShape(Capsule())
                    if isSelectedLLM {
                        Text("Active")
                            .font(.system(size: 9.5, weight: .bold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(Color(red: 0.16, green: 0.80, blue: 0.98).opacity(0.2))
                            .foregroundColor(Color(red: 0.16, green: 0.80, blue: 0.98))
                            .clipShape(Capsule())
                    }
                    Text(displayedSize(for: spec, location: loc))
                        .font(.caption.monospaced())
                        .foregroundColor(.white.opacity(0.5))
                }
                Text("\(spec.role.rawValue) · \(spec.repoID)")
                    .font(.caption)
                    .foregroundColor(.white.opacity(0.65))
                Text(spec.notes)
                    .font(.caption2)
                    .foregroundColor(.white.opacity(0.45))
            }

            Spacer()

            actionControls(for: spec, location: loc)
        }
        .padding(12)
        .background(isSelectedLLM ? Color.white.opacity(0.08) : Color.white.opacity(0.045))
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(isSelectedLLM ? Color(red: 0.16, green: 0.80, blue: 0.98).opacity(0.45) : Color.clear, lineWidth: 1)
        )
    }

    @ViewBuilder
    private func actionControls(for spec: LiteClipModelSpec, location: ModelCacheLocation) -> some View {
        switch location {
        case .liteClipOwned:
            HStack(spacing: 8) {
                Label("Cached", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.bold))
                    .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))

                Button(role: .destructive) {
                    pendingRemovalSpec = spec
                } label: {
                    Image(systemName: "trash")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Remove downloaded model and compiled cache")
                .disabled(vm.isRunning || vm.isDownloadingModels)
            }

        case .sharedExternal(let url, _, let cacheBytes, let sourceApp):
            HStack(spacing: 6) {
                Text("Shared (\(sourceApp))")
                    .font(.system(size: 10.5, weight: .semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Color.blue.opacity(0.18))
                    .foregroundColor(Color(red: 0.45, green: 0.78, blue: 1.0))
                    .clipShape(Capsule())

                if cacheBytes > 0 {
                    Button("Clear Cache") {
                        vm.clearCompiledCache(for: spec)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(vm.isRunning)
                }

                Button {
                    vm.revealFileInFinder(url.path)
                } label: {
                    Image(systemName: "folder")
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Reveal shared model in Finder")
            }

        case .notDownloaded:
            Button("Download") {
                vm.downloadModel(spec)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .disabled(vm.isDownloadingModels)
        }
    }

    private func displayedSize(for spec: LiteClipModelSpec, location: ModelCacheLocation) -> String {
        switch location {
        case .liteClipOwned(_, let m, let c):
            let total = m + c
            return ByteCountFormatter.string(fromByteCount: total, countStyle: .file)
        case .sharedExternal(_, let m, _, _):
            return ByteCountFormatter.string(fromByteCount: m, countStyle: .file)
        case .notDownloaded:
            return spec.formattedSize
        }
    }
}
