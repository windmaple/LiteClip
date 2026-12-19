import SmartClipCore
import SwiftUI

struct SettingsView: View {
    @ObservedObject var vm: SmartClipViewModel
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text("On-Device LiteRT Models")
                        .font(.title3.bold())
                        .foregroundColor(.white)
                    Text("All models come from huggingface.co/litert-community. ANE is prioritized; GPU is used when ANE is N/A.")
                        .font(.caption)
                        .foregroundColor(.white.opacity(0.6))
                }
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.cancelAction)
            }

            HStack(spacing: 12) {
                Label(
                    ModelRegistry.supportsAppleCoreAIANE
                        ? "Apple Core AI ANE: Available (macOS \(ProcessInfo.processInfo.operatingSystemVersion.majorVersion)+)"
                        : "Apple Core AI ANE: Unavailable (using Metal GPU fallback)",
                    systemImage: ModelRegistry.supportsAppleCoreAIANE ? "checkmark.circle.fill" : "info.circle.fill"
                )
                .font(.caption.weight(.semibold))
                .foregroundColor(ModelRegistry.supportsAppleCoreAIANE ? Color(red: 0.24, green: 0.96, blue: 0.49) : .orange)
                Spacer()
                Picker("Gemma 4 Context", selection: $vm.config.gemmaVariant) {
                    ForEach(GemmaContextVariant.allCases) { v in
                        Text(v.displayName).tag(v)
                    }
                }
                .frame(width: 240)
            }
            .padding(10)
            .background(Color.white.opacity(0.05))
            .clipShape(RoundedRectangle(cornerRadius: 10))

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
                    ForEach(SmartClipModelSpec.allSpecs) { spec in
                        modelRow(spec)
                    }
                }
            }
        }
        .padding(20)
        .frame(width: 640, height: 480)
        .background(Color(red: 0.08, green: 0.09, blue: 0.12))
        .preferredColorScheme(.dark)
        .onAppear { vm.refreshModelCacheStatus() }
    }

    private func modelRow(_ spec: SmartClipModelSpec) -> some View {
        let isCached = vm.cachedModelIDs.contains(spec.id)
        let accent: Color = spec.preferredBackend == .ane
            ? Color(red: 0.24, green: 0.96, blue: 0.49)
            : Color(red: 0.68, green: 0.46, blue: 0.99)

        return HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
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
                    Text(spec.formattedSize)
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

            if isCached {
                Label("Cached", systemImage: "checkmark.circle.fill")
                    .font(.caption.weight(.bold))
                    .foregroundColor(Color(red: 0.24, green: 0.96, blue: 0.49))
            } else {
                Button("Download") {
                    vm.downloadModel(spec)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(vm.isDownloadingModels)
            }
        }
        .padding(12)
        .background(Color.white.opacity(0.045))
        .clipShape(RoundedRectangle(cornerRadius: 12))
    }
}
