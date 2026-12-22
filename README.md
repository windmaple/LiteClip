<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="LiteClip Icon">
</p>

<h1 align="center">LiteClip</h1>

An on-device macOS app and debugging CLI for turning long videos (interviews, public speeches, lectures, etc.) into finished 9:16 vertical short videos with active-speaker auto-reframing and dynamic word-by-word subtitles - **100% locally on Apple Silicon using MediaPipe Tasks & LiteRT-LM** (no external API endpoints, no CoreML dependencies, no custom C bridge).

<p align="center">
  <img src="assets/screenshot.png" width="840" alt="LiteClip macOS app screenshot">
</p>

## How it works

LiteClip runs a 4-stage sequential pipeline completely on-device (unloading each model before loading the next to keep Apple Silicon unified memory usage low):

1. **Speech transcription (MediaPipe Tasks Audio / Metal GPU)** - Extracts 16 kHz mono audio and streams it through `MediaPipeTasksAudio` (`AudioTranscriber`) running `Qwen3-ASR 0.6B` (`litert-community/Qwen3-ASR-0.6B`, INT8 `.litertlm`) on Metal GPU across 52 languages/dialects. Acoustic-valley sentence splitting and cross-window stitching produce clean word-level timestamps.
2. **Viral clip selection & boundary refinement (LiteRT-LM / Metal GPU)** - Feeds the timestamped transcript to `Gemma 4 31B` via the official `LiteRTLM` Swift SDK (`Engine` / `Conversation`) with Multi-Token Prediction (MTP) speculative decoding in an isolated `liteclip-llm` helper process. Selected clips are scored (0-100 across Hook, Flow, Engagement, and Shareability), snapped to sentence-complete pause boundaries, and refined against the audio waveform so sentences never cut off mid-word.
3. **Active-speaker auto-reframing (MediaPipe Tasks Vision / ANE)** - Scans every frame of each selected clip via `AVAssetReader` for exact-frame studio shot-cut detection, runs `RF-DETR Nano 320` via `MediaPipeTasksVision` (`ObjectDetector` with `Delegate.npu` on the Apple Neural Engine) on every cut frame and at 4 FPS, and builds a zero-lag centered 9:16 crop trajectory with tripod stabilization.
4. **Hardware rendering & dynamic subtitles (VideoToolbox + CoreImage)** - Composites the tracked 9:16 crop with word-by-word animated captions (4 styles) and exports hardware-encoded H.264 `.mp4` + `.srt` files with smooth audio edge fades.

## On-device model stack

| Stage | Model | Runtime & Hardware | Purpose |
| :--- | :--- | :--- | :--- |
| **ASR (Transcription)** | [`litert-community/Qwen3-ASR-0.6B`](https://huggingface.co/litert-community/Qwen3-ASR-0.6B) (`qwen3_asr_0.6b_5s_i8.litertlm`, ~960 MB) | **`MediaPipeTasksAudio`** (Metal GPU) | Fast 52-language/dialect speech-to-text via `AudioTranscriber` with streaming timestamps & word timing alignment |
| **LLM (Viral Clip Selection)** | [`litert-community/gemma-4-31B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-31B-it-litert-lm) (`gemma-4-31B-it-gpu.litertlm`, 20.1 GB) | **`LiteRTLM` Swift SDK** (Metal GPU + MTP) | Gemma 4 31B dense model with MTP speculative decoding for viral clip selection & scoring (32GB+ Macs) |
| **Vision (Auto-Reframe)** | [`litert-community/MediaPipe-ObjectDetector-RFDETR-Nano`](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-RFDETR-Nano) (`rfdetr_nano_ane_apple_silicon_320_q100.tflite`) | **`MediaPipeTasksVision`** (ANE / `.npu`) | `ObjectDetector` on Apple Neural Engine for active speaker tracking + exact-frame shot-cut detection |

## Features

- **Drop-and-go short video studio**: Drop any `.mp4`, `.mov`, `.m4v`, `.mkv`, or `.webm` video to run the full pipeline automatically.
- **MediaPipe Tasks Audio multilingual transcription**: `Qwen3-ASR 0.6B` runs natively on Metal GPU via `MediaPipeTasksAudio.AudioTranscriber` with acoustic-valley sentence splitting and energy-aligned word timings.
- **Viral clip discovery & scoring**: `Gemma 4 31B` runs via the official `LiteRTLM` Swift SDK (Metal GPU + MTP speculative decoding) in an isolated helper process so ~20 GB of GPU memory is reclaimed immediately after clip selection.
- **MediaPipe Tasks Vision active-speaker reframing**: `RF-DETR Nano` runs via `MediaPipeTasksVision.ObjectDetector` on ANE (`Delegate.npu`) with exact-frame shot-cut snapping and zero-lag centered smoothing so vertical framing feels hand-edited.
- **Dynamic word-by-word subtitles**: 4 styles (**Viral Pop**, **Karaoke Pill**, **Neon Glow**, **Minimal Clean**) with active-word scale pop, inline caption editing, trim steppers, and hardware-accelerated VideoToolbox H.264 `.mp4` + `.srt` export.
- **Local model management**: Inspect, pre-download, or remove locally cached model weights and compiled caches from either the **LiteRT Models** UI sheet or `liteclip-cli models`.
- **Stage-by-stage debugging CLI (`liteclip-cli`)**: Run the entire pipeline or isolate/inspect any individual stage (`models`, `transcribe`, `analyze`, `track`, `render`).

## Building & running

Requires Apple Silicon (`arm64`) with Swift 6.2+ / Xcode 26+ toolchain (macOS 15+; macOS 27+ enables MediaPipe `Delegate.npu` Apple Neural Engine dispatch for RF-DETR Nano).

**Hardware & memory:** Tested on an Apple M3 Pro Mac with 36 GB unified memory. The clip-selection LLM (`Gemma 4 31B` on Metal GPU via `LiteRTLM`) can use up to ~20 GB of GPU memory, so a 32 GB+ Mac is recommended. LiteClip runs Gemma 4 31B in an isolated `liteclip-llm` helper process so GPU memory is reclaimed immediately after clip discovery, and unloads each stage before loading the next.

```bash
./build_app.sh
open LiteClip.app
```

*(Note: `./build_app.sh` sets `GIT_LFS_SKIP_SMUDGE=1` automatically so SwiftPM resolves `google-ai-edge/LiteRT-LM` even if `git-lfs` is not installed. If invoking `swift build` or `swift test` directly, prefix with `GIT_LFS_SKIP_SMUDGE=1`.)*

## CLI usage (`liteclip-cli`)

You can run via `swift run liteclip-cli ...` or directly via `./LiteClip.app/Contents/MacOS/liteclip-cli ...`:

```bash
# 1. Inspect, download, or remove on-device models
./LiteClip.app/Contents/MacOS/liteclip-cli models
./LiteClip.app/Contents/MacOS/liteclip-cli models --download-all
./LiteClip.app/Contents/MacOS/liteclip-cli models --download gemma4-31b-gpu
./LiteClip.app/Contents/MacOS/liteclip-cli models --remove gemma4-31b-gpu
./LiteClip.app/Contents/MacOS/liteclip-cli models --remove-all

# 2. Full end-to-end LiteClip pipeline
./LiteClip.app/Contents/MacOS/liteclip-cli run long_podcast.mp4 \
  --out ./shorts_out \
  --clips 3 \
  --length auto \
  --style pop \
  --aspect 9:16

# 3. Debug individual stages
./LiteClip.app/Contents/MacOS/liteclip-cli transcribe long_podcast.mp4 --out transcript.json --srt full.srt
./LiteClip.app/Contents/MacOS/liteclip-cli analyze transcript.json --clips 3 --length auto --out clips.json
./LiteClip.app/Contents/MacOS/liteclip-cli track long_podcast.mp4 --start 10 --end 40 --fps 4 --verbose --out track.json
./LiteClip.app/Contents/MacOS/liteclip-cli render long_podcast.mp4 --start 10 --end 40 --transcript transcript.json --track track.json --style pill --out short_1.mp4
```

## Architecture

- `Sources/LiteClipCore/` - UI-free engine shared by both the macOS app and `liteclip-cli` (no custom C bridge):
  - `Models/` - Data models, `SRTFormatter`, and `ModelRegistry`.
  - `Runtime/` - `Qwen3ASREngine` (`MediaPipeTasksAudio.AudioTranscriber`), `Gemma4ClipAnalyzer` (orchestrates `liteclip-llm`), and `RFDETRReframer` (`MediaPipeTasksVision.ObjectDetector`).
  - `Video/` - `VideoInspector`, `DynamicSubtitleRenderer`, and `ShortVideoExporter` (AVFoundation + CoreImage + VideoToolbox).
  - `Pipeline/` - `LiteClipPipeline` end-to-end orchestrator.
- `Sources/liteclip-llm/` - Isolated `LiteRTLM` Swift SDK worker for Gemma 4 31B (prevents duplicate MediaPipe/LiteRT-LM static C++ runtime collisions and ensures 100% GPU memory reclamation after clip discovery).
- `Sources/LiteClipApp/` - Native SwiftUI macOS studio app.
- `Sources/liteclip-cli/` - Debugging & automation CLI.
