import argparse
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

MODEL = (
    Path(__file__).resolve().parent
    / "models"
    / "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
)


def decode(recognizer, stream, rate, samples):
    stream.accept_waveform(rate, samples)
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)


def transcribe_wav(recognizer, stream, path):
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError("Use a mono, 16-bit PCM WAV file.")
        rate = audio.getframerate()
        while data := audio.readframes(rate // 10):
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            decode(recognizer, stream, rate, samples)
    return rate


def transcribe_microphone(recognizer, stream):
    import sounddevice as sd

    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    frames = rate // 10
    print("Listening. Press Ctrl+C to finish.", file=sys.stderr)
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32") as microphone:
        try:
            while True:
                samples, overflowed = microphone.read(frames)
                if overflowed:
                    print("Microphone buffer overflowed. Some audio was lost.", file=sys.stderr)
                decode(recognizer, stream, rate, samples[:, 0])
        except KeyboardInterrupt:
            pass
    return rate


def main():
    parser = argparse.ArgumentParser(description="Transcribe locally with Nemotron 3.5.")
    parser.add_argument("--wav", type=Path, help="Transcribe a mono, 16-bit PCM WAV.")
    parser.add_argument("--language", default="auto", help="Language prompt, such as uk or en.")
    parser.add_argument("--copy", action="store_true", help="Copy the transcript to the macOS clipboard.")
    args = parser.parse_args()
    if args.copy and sys.platform != "darwin":
        parser.error("--copy requires macOS.")

    encoder = MODEL / "encoder.int8.onnx"
    decoder = MODEL / "decoder.int8.onnx"
    joiner = MODEL / "joiner.int8.onnx"
    tokens = MODEL / "tokens.txt"
    if not all(path.is_file() for path in (encoder, decoder, joiner, tokens)):
        parser.error(f"Model files missing from {MODEL}. Follow the download steps in README.md.")

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(tokens),
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        provider="cpu",
    )
    stream = recognizer.create_stream()
    stream.set_option("language", args.language)
    if args.wav:
        rate = transcribe_wav(recognizer, stream, args.wav)
    else:
        rate = transcribe_microphone(recognizer, stream)

    stream.accept_waveform(rate, np.zeros(rate, dtype=np.float32))
    stream.input_finished()
    while recognizer.is_ready(stream):
        recognizer.decode_stream(stream)

    text = recognizer.get_result(stream).strip()
    if not text:
        print("No speech recognized.", file=sys.stderr)
        return
    print(text)
    if args.copy:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)


if __name__ == "__main__":
    main()
