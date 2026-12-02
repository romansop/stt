# Nemotron speech-to-text for VS Code on Apple silicon

This repository packages NVIDIA Nemotron-3.5 ASR Streaming 0.6B for local dictation from the VS Code terminal on a MacBook Pro with M5. It uses the multilingual sherpa-onnx INT8 transducer with 560 ms chunks and runs on the ARM64 CPU. The model archive, checksum, and license are published in [GitHub Releases](https://github.com/romansop/stt/releases/tag/nemotron-3.5-560ms-int8).

## Set up on the Mac

Open the repository folder in VS Code. In the integrated terminal, run `python3 -c 'import platform; print(platform.machine())'` and check for `arm64`. Use native Python 3.12 or 3.13 for the commands below.

```bash
git clone https://github.com/romansop/stt.git
cd stt
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

model=sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11
release=https://github.com/romansop/stt/releases/download/nemotron-3.5-560ms-int8
mkdir -p models
(
  cd models &&
  curl -fL --retry 3 -o "$model.tar.bz2" "$release/$model.tar.bz2" &&
  curl -fL --retry 3 -o SHA256SUMS "$release/SHA256SUMS" &&
  shasum -a 256 -c SHA256SUMS &&
  tar -xf "$model.tar.bz2"
)
```

If you already cloned the repository, start at `python3 -m venv .venv`. The [upstream sherpa-onnx archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11.tar.bz2) is also available from k2-fsa.

## Dictate into VS Code

```bash
.venv/bin/python transcribe.py --language uk --copy
```

Grant microphone access to Visual Studio Code if macOS asks. Speak, press **Ctrl+C** in the terminal to finish, then press **Cmd+V** in the editor or chat input. Use `--language en` for English or omit the option for automatic language detection. Audio processing takes place locally after setup.

To check the model without microphone access, use the bundled Japanese audio.

```bash
.venv/bin/python transcribe.py --language ja --wav models/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11/test_wavs/ja.wav
```

## Model provenance

The model is the [sherpa-onnx export](https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html) of [NVIDIA Nemotron-3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). “Nemotron” model family © NVIDIA CORPORATION & AFFILIATES. Licensed under [OpenMDW-1.1](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/blob/main/OpenMDW-1.1.txt).
