<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="LiteClip Icon">
</p>

<h1 align="center">LiteClip</h1>

An on-device macOS app and debugging CLI for turning long videos into finished 9:16 vertical short videos with active-speaker auto-reframing and dynamic word-by-word subtitles - **100% locally on Apple Silicon using LiteRT and Apple Core AI** (no external API endpoints).

## On-device model stack

| Stage | Model | Hardware | Purpose |
| :--- | :--- | :--- | :--- |
| **ASR (Transcription)** | [`Ray00000/Qwen3-ASR-0.6B-CoreAI-ANE`](https://huggingface.co/Ray00000/Qwen3-ASR-0.6B-CoreAI-ANE) (`v1/qwen3-asr-0.6b`, ~773 MB) | **ANE** (macOS 27 Core AI) | Fast (~16-20x real-time) multilingual speech-to-text with pause-driven VAD & word timing alignment |
| **LLM (Default - MoE)** | [`litert-community/gemma-4-26B-A4B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm) (`gemma-4-26B-A4B-it-gpu.litertlm`, 16.7 GB) | **Metal GPU** (LiteRT-LM + MTP) | Fast Gemma 4 26B MoE (4B active) viral clip selection, 0-100 scoring, hooks, and keywords |
| **LLM (Dense 31B)** | [`litert-community/gemma-4-31B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-31B-it-litert-lm) (`gemma-4-31B-it-gpu.litertlm`, 20.1 GB) | **Metal GPU** (LiteRT-LM + MTP) | Highest-quality Gemma 4 31B dense model with MTP speculative decoding & up to 256K context (32GB+ Macs) |
| **Vision (Auto-Reframe)** | [`litert-community/MediaPipe-ObjectDetector-RFDETR-Nano`](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-RFDETR-Nano) (`rfdetr_nano_ane_apple_silicon_320_q100.tflite`) | **ANE** | 100% single-partition ANE active speaker & subject tracking + exact-frame shot-cut detection (~15 ms/frame) |

## Features

- **Drop-and-go short video studio**: Drop any `.mp4`, `.mov`, `.m4v`, `.mkv`, or `.webm` video to run the full pipeline automatically.
- **Fast ANE transcription**: Qwen3-ASR 0.6B runs natively on the Apple Neural Engine via macOS 27 Core AI (`audio_encoder.aimodel` + `decoder.aimodel`) with VAD windowing and energy-aligned word timings.
- **Viral clip discovery & scoring**: Gemma 4 26B-A4B (Metal GPU with MTP speculative decoding) identifies the strongest standalone clips at your chosen target length (`~15s`, `~30s`, `~60s`, or `Auto`), ranks them with a 0-100 Virality Score and 4-pillar breakdown, and extracts highlight keywords.
- **Active-speaker 9:16 auto-reframing**: RF-DETR Nano (ANE) tracks speakers across frames, preserves sharp camera cuts, and applies deadzone-damped smoothing so vertical framing feels hand-edited.
- **Dynamic word-by-word subtitles**: 4 styles (**Viral Pop**, **Karaoke Pill**, **Neon Glow**, **Minimal Clean**) with active-word scale pop, keyword color accents, inline caption editing, trim steppers, and hardware-accelerated VideoToolbox H.264 `.mp4` + `.srt` export.
- **Local model management**: Inspect, pre-download, or remove locally cached model weights and compiled caches from either the **LiteRT Models** UI sheet or `liteclip-cli models`.
- **Stage-by-stage debugging CLI (`liteclip-cli`)**: Run the entire pipeline or isolate/inspect any individual stage (`models`, `transcribe`, `analyze`, `track`, `render`).

## Building & running

Requires Apple Silicon (`arm64`) with Swift 6 / Xcode toolchain and macOS 27+ for Apple Core AI ANE acceleration.

```bash
./build_app.sh
open LiteClip.app
```

## CLI usage (`liteclip-cli`)

You can run via `swift run liteclip-cli ...` or directly via `./LiteClip.app/Contents/MacOS/liteclip-cli ...`:

```bash
# 1. Inspect, download, or remove on-device models
./LiteClip.app/Contents/MacOS/liteclip-cli models
./LiteClip.app/Contents/MacOS/liteclip-cli models --download-all
./LiteClip.app/Contents/MacOS/liteclip-cli models --download gemma4-26b-a4b-gpu
./LiteClip.app/Contents/MacOS/liteclip-cli models --remove gemma4-26b-a4b-gpu
./LiteClip.app/Contents/MacOS/liteclip-cli models --remove-all

# 2. Full end-to-end LiteClip pipeline
./LiteClip.app/Contents/MacOS/liteclip-cli run long_podcast.mp4 \
  --out ./shorts_out \
  --clips 3 \
  --length 15s \
  --style pop \
  --aspect 9:16

# 3. Debug individual stages
./LiteClip.app/Contents/MacOS/liteclip-cli transcribe long_podcast.mp4 --out transcript.json --srt full.srt
./LiteClip.app/Contents/MacOS/liteclip-cli analyze transcript.json --clips 3 --length 15s --out clips.json
./LiteClip.app/Contents/MacOS/liteclip-cli track long_podcast.mp4 --start 10 --end 40 --fps 2 --verbose --out track.json
./LiteClip.app/Contents/MacOS/liteclip-cli render long_podcast.mp4 --start 10 --end 40 --transcript transcript.json --track track.json --style pill --out short_1.mp4
```

## Architecture

- `Sources/CLiteRTBridge/` - Minimal ABI-exact C header bridging the LiteRT C runtime API exported by `CLiteRTLM_mac.xcframework`.
- `Sources/LiteClipCore/` - UI-free engine shared by both the macOS app and `liteclip-cli`:
  - `Models/` - Data models, `SRTFormatter`, and `ModelRegistry`.
  - `Runtime/` - `LiteRTDispatchManager`, `Qwen3CoreAIANE` + `Qwen3ASREngine` (ANE), `Gemma4ClipAnalyzer` (Gemma 4 26B-A4B Metal GPU), and `RFDETRReframer` (ANE).
  - `Video/` - `VideoInspector`, `DynamicSubtitleRenderer`, and `ShortVideoExporter` (AVFoundation + CoreImage + VideoToolbox).
  - `Pipeline/` - `LiteClipPipeline` end-to-end orchestrator.
- `Sources/LiteClipApp/` - Native SwiftUI macOS studio app.
- `Sources/liteclip-cli/` - Debugging & automation CLI.
