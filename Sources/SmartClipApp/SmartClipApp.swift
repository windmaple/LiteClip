import AppKit
import SmartClipCore
import SwiftUI

enum SmartClipBranding {
    static let logoImage: NSImage? = {
        if let url = Bundle.main.url(forResource: "AppLogo", withExtension: "png"),
           let img = NSImage(contentsOf: url) {
            return img
        }
        // Fallback when running via `swift run` outside the .app bundle
        let localCandidates = [
            "Resources/AppLogo.png",
            "assets/icon.png"
        ]
        for rel in localCandidates {
            if let img = NSImage(contentsOfFile: rel) {
                return img
            }
        }
        return nil
    }()
}

struct SmartClipLogoView: View {
    let size: CGFloat

    var body: some View {
        if let nsImage = SmartClipBranding.logoImage {
            Image(nsImage: nsImage)
                .resizable()
                .interpolation(.high)
                .aspectRatio(contentMode: .fit)
                .frame(width: size, height: size)
                .shadow(color: Color.black.opacity(0.28), radius: max(2, size * 0.12), y: max(1, size * 0.05))
        } else {
            Image(systemName: "sparkles.tv.fill")
                .font(.system(size: size * 0.65, weight: .bold))
                .foregroundStyle(
                    LinearGradient(
                        colors: [Color(red: 0.24, green: 0.96, blue: 0.49), Color(red: 0.16, green: 0.80, blue: 0.98)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
        }
    }
}

final class SmartClipAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        if let icon = SmartClipBranding.logoImage {
            NSApp.applicationIconImage = icon
        }
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct SmartClipApp: App {
    @NSApplicationDelegateAdaptor(SmartClipAppDelegate.self) var appDelegate
    @StateObject private var vm = SmartClipViewModel()

    var body: some Scene {
        WindowGroup("SmartClip") {
            ContentView(vm: vm)
                .frame(minWidth: 1080, minHeight: 700)
        }
        .windowStyle(.titleBar)
        .defaultSize(width: 1280, height: 820)
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("Open Video...") {
                    vm.openVideoPanel()
                }
                .keyboardShortcut("o", modifiers: .command)

                Divider()

                Button("Generate Viral Shorts") {
                    vm.startFullPipeline()
                }
                .keyboardShortcut("r", modifiers: .command)
                .disabled(vm.sourceVideoURL == nil || vm.isRunning)

                Button("Render Selected Short") {
                    vm.reExportSelectedClip()
                }
                .keyboardShortcut("e", modifiers: .command)
                .disabled(vm.selectedClip == nil || vm.isExportingSingle || vm.isRunning)

                Divider()

                Button("LiteRT Model Manager...") {
                    vm.showSettingsSheet = true
                }
                .keyboardShortcut(",", modifiers: .command)
            }
        }
    }
}
