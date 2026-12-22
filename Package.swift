// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "LiteClip",
    platforms: [
        .macOS(.v15)
    ],
    products: [
        .library(name: "LiteClipCore", targets: ["LiteClipCore"]),
        .executable(name: "LiteClip", targets: ["LiteClipApp"]),
        .executable(name: "liteclip-cli", targets: ["liteclip-cli"]),
        .executable(name: "liteclip-llm", targets: ["liteclip-llm"])
    ],
    dependencies: [
        .package(url: "https://github.com/google-ai-edge/mediapipe", from: "1.5.0"),
        .package(url: "https://github.com/google-ai-edge/LiteRT-LM", from: "0.21.0")
    ],
    targets: [
        .target(
            name: "LiteClipCore",
            dependencies: [
                .product(name: "MediaPipeTasksAudio", package: "mediapipe"),
                .product(name: "MediaPipeTasksVision", package: "mediapipe")
            ],
            path: "Sources/LiteClipCore",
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
        // Isolated LiteRT-LM Swift worker process so MediaPipeTasksAudio (MediaPipeTasksLmRuntime)
        // and LiteRTLM (CLiteRTLM_mac) never load duplicate C++ runtimes into the same address space,
        // and so Gemma 4 31B's ~20 GB Metal GPU footprint is 100% reclaimed when clip selection finishes.
        .executableTarget(
            name: "liteclip-llm",
            dependencies: [
                .product(name: "LiteRTLM", package: "LiteRT-LM")
            ],
            path: "Sources/liteclip-llm",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .executableTarget(
            name: "LiteClipApp",
            dependencies: ["LiteClipCore"],
            path: "Sources/LiteClipApp",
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
            name: "liteclip-cli",
            dependencies: ["LiteClipCore"],
            path: "Sources/liteclip-cli",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        ),
        .testTarget(
            name: "LiteClipCoreTests",
            dependencies: ["LiteClipCore"],
            path: "Tests/LiteClipCoreTests",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
