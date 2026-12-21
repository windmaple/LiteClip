<p align="center">
  <img src="assets/icon.png" width="128" height="128" alt="LiteClip Icon">
</p>

<h1 align="center">LiteClip</h1>

An on-device macOS app and debugging CLI for turning long videos into finished 9:16 vertical short videos with active-speaker auto-reframing and dynamic word-by-word subtitles - **100% locally on Apple Silicon using LiteRT** (no external API endpoints, no CoreML dependencies).

<p align="center">
  <img src="assets/screenshot.png" width="840" alt="LiteClip macOS app screenshot">
</p>

## How it works

LiteClip runs a 4-stage sequential pipeline completely on-device (unloading each model before loading the next to keep Apple Silicon unified memory usage low):

1. **Speech transcription (Metal GPU)** - Extracts 16 kHz mono audio, splits it on real spoken pauses via energy VAD, and transcribes each span using overlapping 5-second windows with `Qwen3-ASR 0.6B` (`litert-community/Qwen3-ASR-0.6B`, INT8 `.litertlm`) via LiteRT on Metal GPU (~10-15x real-time across 52 languages/dialects). Overlap seam merging, acoustic-valley sentence splitting, and cross-window stitching produce clean word-level timestamps.
2. **Viral clip selection & boundary refinement (Metal GPU)** - Feeds the timestamped transcript to `Gemma 4 31B` via LiteRT-LM with Multi-Token Prediction (MTP) speculative decoding and local-attention ringbuffers. Selected clips are scored (0-100 across Hook, Flow, Engagement, and Shareability), snapped to sentence-complete pause boundaries, and refined against the audio waveform so sentences never cut off mid-word.
3. **Active-speaker auto-reframing (ANE)** - Scans every frame of each selected clip via `AVAssetReader` for exact-frame studio shot-cut detection, runs `RF-DETR Nano 320` on the Apple Neural Engine (~15 ms/frame via LiteRT) on every cut frame and at 4 FPS, and builds a zero-lag centered 9:16 crop trajectory with tripod stabilization.
4. **Hardware rendering & dynamic subtitles (VideoToolbox + CoreImage)** - Composites the tracked 9:16 crop with word-by-word animated captions (4 styles) and exports hardware-encoded H.264 `.mp4` + `.srt` files with smooth audio edge fades.

## On-device model stack

| Stage | Model | Hardware | Purpose |
| :--- | :--- | :--- | :--- |
| **ASR (Transcription)** | [`litert-community/Qwen3-ASR-0.6B`](https://huggingface.co/litert-community/Qwen3-ASR-0.6B) (`qwen3_asr_0.6b_5s_i8.litertlm`, ~960 MB) | **Metal GPU** (LiteRT) | Fast (~10-15x real-time) 52-language/dialect speech-to-text with pause-driven VAD, 5s overlap seam merging & word timing alignment |
| **LLM (Viral Clip Selection)** | [`litert-community/gemma-4-31B-it-litert-lm`](https://huggingface.co/litert-community/gemma-4-31B-it-litert-lm) (`gemma-4-31B-it-gpu.litertlm`, 20.1 GB) | **Metal GPU** (LiteRT-LM + MTP) | Gemma 4 31B dense model with MTP speculative decoding, local-attention ringbuffers & up to 256K context (32GB+ Macs) |
| **Vision (Auto-Reframe)** | [`litert-community/MediaPipe-ObjectDetector-RFDETR-Nano`](https://huggingface.co/litert-community/MediaPipe-ObjectDetector-RFDETR-Nano) (`rfdetr_nano_ane_apple_silicon_320_q100.tflite`) | **ANE** (LiteRT) | 100% single-partition ANE active speaker & subject tracking + exact-frame shot-cut detection (~15 ms/frame) |

## Features

- **Drop-and-go short video studio**: Drop any `.mp4`, `.mov`, `.m4v`, `.mkv`, or `.webm` video to run the full pipeline automatically.
- **Pure LiteRT multilingual transcription**: Qwen3-ASR 0.6B (`qwen3_asr_0.6b_5s_i8.litertlm`) runs natively on Metal GPU via LiteRT C API with pause-driven VAD, 5-second overlapping window seam merging, and energy-aligned word timings.
- **Viral clip discovery & scoring**: Gemma 4 31B (Metal GPU with MTP speculative decoding & local-attention ringbuffers) identifies the strongest standalone clips at your chosen target length (`Auto`, `~15s`, `~30s`, or `~60s`) and ranks them with a 0-100 Virality Score and 4-pillar breakdown.
- **Active-speaker 9:16 auto-reframing**: RF-DETR Nano (ANE) tracks speakers across frames with exact-frame shot-cut snapping and zero-lag centered smoothing so vertical framing feels hand-edited.
- **Dynamic word-by-word subtitles**: 4 styles (**Viral Pop**, **Karaoke Pill**, **Neon Glow**, **Minimal Clean**) with active-word scale pop, inline caption editing, trim steppers, and hardware-accelerated VideoToolbox H.264 `.mp4` + `.srt` export.
- **Local model management**: Inspect, pre-download, or remove locally cached model weights and compiled caches from either the **LiteRT Models** UI sheet or `liteclip-cli models`.
- **Stage-by-stage debugging CLI (`liteclip-cli`)**: Run the entire pipeline or isolate/inspect any individual stage (`models`, `transcribe`, `analyze`, `track`, `render`).

## Building & running

Requires Apple Silicon (`arm64`) with Swift 6 / Xcode toolchain (macOS 15+; macOS 27+ enables LiteRT ANE dispatch for RF-DETR Nano).

**Hardware & memory:** Tested on an Apple M3 Pro Mac with 36 GB unified memory. The clip-selection LLM (`Gemma 4 31B` on Metal GPU at 16K context) can use up to ~20 GB of GPU memory (plus host overhead during long prefills), so a 32 GB+ Mac is recommended. LiteClip automatically unloads each stage's model before loading the next and steps down the LLM context length if GPU memory is tight.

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

- `Sources/CLiteRTBridge/` - Minimal ABI-exact C header bridging the LiteRT C runtime API exported by `CLiteRTLM_mac.xcframework`.
- `Sources/LiteClipCore/` - UI-free engine shared by both the macOS app and `liteclip-cli`:
  - `Models/` - Data models, `SRTFormatter`, and `ModelRegistry`.
  - `Runtime/` - `LiteRTDispatchManager`, `Qwen3LiteRTASR` + `Qwen3ASREngine` (LiteRT Metal GPU), `Gemma4ClipAnalyzer` (Gemma 4 31B Metal GPU), and `RFDETRReframer` (ANE).
  - `Video/` - `VideoInspector`, `DynamicSubtitleRenderer`, and `ShortVideoExporter` (AVFoundation + CoreImage + VideoToolbox).
  - `Pipeline/` - `LiteClipPipeline` end-to-end orchestrator.
- `Sources/LiteClipApp/` - Native SwiftUI macOS studio app.
- `Sources/liteclip-cli/` - Debugging & automation CLI.
