// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "SmartClip",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "SmartClipCore", targets: ["SmartClipCore"]),
        .executable(name: "SmartClip", targets: ["SmartClipApp"]),
        .executable(name: "smartclip-cli", targets: ["smartclip-cli"])
    ],
    targets: [
        // Official Google AI Edge LiteRT-LM v0.21.0 macOS binary (includes both LiteRT-LM & LiteRT C runtime)
        .binaryTarget(
            name: "CLiteRTLM_mac",
            url: "https://github.com/google-ai-edge/LiteRT-LM/releases/download/v0.21.0/CLiteRTLM_mac.xcframework.zip",
            checksum: "66eaa42dd57674203788a013d002fc6ac16da82a2608b84ebe25f98ac5da224e"
        ),
        // Minimal ABI-exact C declarations for LiteRT C API symbols exported by libCLiteRTLM_mac.dylib
        .target(
            name: "CLiteRTBridge",
            path: "Sources/CLiteRTBridge",
            publicHeadersPath: "include"
        ),
        .target(
            name: "SmartClipCore",
            dependencies: [
                "CLiteRTLM_mac",
                "CLiteRTBridge"
            ],
            path: "Sources/SmartClipCore",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ],
            linkerSettings: [
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("AppKit"),
                .linkedFramework("Accelerate"),
                .linkedFramework("VideoToolbox"),
                .linkedFramework("QuartzCore")
            ]
        ),
        .executableTarget(
            name: "SmartClipApp",
            dependencies: ["SmartClipCore"],
            path: "Sources/SmartClipApp",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ],
            linkerSettings: [
                .linkedFramework("Cocoa"),
                .linkedFramework("SwiftUI"),
                .linkedFramework("AVKit"),
                .linkedFramework("UniformTypeIdentifiers"),
                .unsafeFlags(["-Xlinker", "-rpath", "-Xlinker", "@executable_path/../Frameworks"])
            ]
        ),
        .executableTarget(
            name: "smartclip-cli",
            dependencies: ["SmartClipCore"],
            path: "Sources/smartclip-cli",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "SmartClipCoreTests",
            dependencies: ["SmartClipCore"],
            path: "Tests/SmartClipCoreTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
