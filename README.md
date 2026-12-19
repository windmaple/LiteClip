<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="SmartClip Icon">
</p>

<h1 align="center">SmartClip</h1>

An on-device macOS app and debugging CLI for turning long videos into finished 9:16 vertical short videos with active-speaker auto-reframing and dynamic word-by-word subtitles - **100% locally on Apple Silicon using LiteRT** (no external API endpoints).

## On-device LiteRT model stack

All models are sourced from [huggingface.co/litert-community](https://huggingface.co/litert-community), prioritizing **Apple Neural Engine (ANE)** via Apple Core AI (`libLiteRtDispatch_AppleCoreAI.dylib`), with **Metal GPU** used whenever ANE is N/A:

| Stage | Model (`litert-community`) | Hardware | Purpose |
| :--- | :--- | :--- | :--- |
| **LLM (Viral Clip Selection)** | [`gemma-4-E2B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm) (`gemma-4-E2B-it_coreai_4k.litertlm` / `coreai_4k_32k`) | **ANE** (Metal GPU fallback on macOS < 27) | Finds viral highlights, scores Hook/Flow/Engagement/Shareability (0-100), writes titles & hooks, picks power keywords for caption pops |
| **Vision (Auto-Reframe)** | [`MediaPipe-ObjectDetector-RFDETR-Nano`](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-RFDETR-Nano) (`rfdetr_nano_ane_apple_silicon_320_q100.tflite`) | **ANE** (Metal GPU fallback) | 100% single-partition ANE active speaker & subject tracking + shot-cut detection + smooth 9:16 crop trajectory (~15-30 ms/frame) |
| **ASR (Transcription)** | [`Qwen3-ASR-1.7B`](https://huggingface.co/litert-community/Qwen3-ASR-1.7B) (`Qwen3-ASR-1.7B.litertlm`) | **Metal GPU** (ANE N/A on `litert-community`) | Multilingual speech-to-text (30 languages) with VAD windowing & speech-energy-guided word timing alignment |

## Features

- **Drop-and-go short video studio**: Drop any `.mp4`, `.mov`, `.m4v`, `.mkv`, or `.webm` video to run the full pipeline automatically.
- **Viral clip discovery & scoring**: Gemma 4 E2B (ANE with MTP speculative decoding) identifies the strongest standalone clips, ranks them with a 0-100 Virality Score and 4-pillar breakdown, and extracts power keywords.
- **Active-speaker 9:16 auto-reframing**: RF-DETR Nano (ANE) tracks speakers across frames, preserves sharp camera cuts, and applies deadzone-damped smoothing so vertical framing feels hand-edited.
- **Dynamic word-by-word subtitles**: 4 styles (**Viral Pop**, **Karaoke Pill**, **Neon Glow**, **Minimal Clean**) with active-word scale pop, keyword color accents, inline caption editing, trim steppers, and hardware-accelerated VideoToolbox H.264 `.mp4` + `.srt` export.
- **Stage-by-stage debugging CLI (`smartclip-cli`)**: Run the entire pipeline or isolate/inspect any individual stage (`models`, `transcribe`, `analyze`, `track`, `render`).

## Building & running

Requires Apple Silicon (`arm64`) with Swift 6 / Xcode toolchain. Apple Core AI ANE acceleration requires macOS 27+; macOS 15+ falls back automatically to Metal GPU.

```bash
./build_app.sh
open SmartClip.app
```

## CLI usage (`smartclip-cli`)

You can run via `swift run smartclip-cli ...` or directly via `./SmartClip.app/Contents/MacOS/smartclip-cli ...`:

```bash
# 1. Inspect or pre-download the ANE-first LiteRT model stack
./SmartClip.app/Contents/MacOS/smartclip-cli models --download-all

# 2. Full end-to-end SmartClip pipeline
./SmartClip.app/Contents/MacOS/smartclip-cli run long_podcast.mp4 \
  --out ./shorts_out \
  --clips 3 \
  --min-sec 15 \
  --max-sec 60 \
  --style pop \
  --aspect 9:16

# 3. Debug individual stages
./SmartClip.app/Contents/MacOS/smartclip-cli transcribe long_podcast.mp4 --out transcript.json --srt full.srt
./SmartClip.app/Contents/MacOS/smartclip-cli analyze transcript.json --clips 3 --gemma 4k --out clips.json
./SmartClip.app/Contents/MacOS/smartclip-cli track long_podcast.mp4 --start 10 --end 40 --fps 2 --verbose --out track.json
./SmartClip.app/Contents/MacOS/smartclip-cli render long_podcast.mp4 --start 10 --end 40 --transcript transcript.json --track track.json --style pill --out short_1.mp4
```

## Architecture

- `Sources/CLiteRTBridge/` - Minimal ABI-exact C header bridging the LiteRT C runtime API exported by `CLiteRTLM_mac.xcframework`.
- `Sources/SmartClipCore/` - UI-free engine shared by both the macOS app and `smartclip-cli`:
  - `Models/` - Data models, `SRTFormatter`, and Hugging Face `litert-community` `ModelRegistry`.
  - `Runtime/` - `LiteRTDispatchManager`, `Qwen3ASREngine` (Metal GPU), `Gemma4ClipAnalyzer` (ANE), and `RFDETRReframer` (ANE).
  - `Video/` - `VideoInspector`, `DynamicSubtitleRenderer`, and `ShortVideoExporter` (AVFoundation + CoreImage + VideoToolbox).
  - `Pipeline/` - `SmartClipPipeline` end-to-end orchestrator.
- `Sources/SmartClipApp/` - Native SwiftUI macOS studio app.
- `Sources/smartclip-cli/` - Debugging & automation CLI.
