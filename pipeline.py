"""Local model adapter and explicitly labeled canned call demonstrations."""

import io
import struct
import tempfile
import threading
import time
import wave
from pathlib import Path

from catalog import dry_run, validate_calls

FIXTURES = {
    "focus": {"label": "Play focus music and use dark mode", "calls": [
        {"name": "play_music", "arguments": {"playlist": "focus"}},
        {"name": "set_theme", "arguments": {"theme": "dark"}}]},
    "code": {"label": "Open the current workspace and show Git status", "calls": [
        {"name": "open_editor", "arguments": {"workspace": "current"}},
        {"name": "git_status", "arguments": {}}]},
    "timer": {"label": "Set a ten minute timer", "calls": [
        {"name": "set_timer", "arguments": {"minutes": 10}}]},
    "unknown": {"label": "No supported action", "calls": [
        {"name": "no_action", "arguments": {}}]},
}


def inspect_wav(data):
    if not isinstance(data, bytes) or len(data) > 6_000_000:
        raise ValueError("WAV must be at most 6 MB")
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF WAVE header")
    if struct.unpack_from("<I", data, 4)[0] != len(data) - 8:
        raise ValueError("RIFF size does not match the WAV payload")
    position, data_sizes = 12, []
    while position < len(data):
        if position + 8 > len(data):
            raise ValueError("Truncated WAV chunk header")
        kind, size = struct.unpack_from("<4sI", data, position)
        end = position + 8 + size
        if end > len(data) or end + size % 2 > len(data):
            raise ValueError("Truncated WAV chunk")
        if kind == b"data":
            data_sizes.append(size)
        position = end + size % 2
    if len(data_sizes) != 1:
        raise ValueError("Exactly one PCM data chunk is required")
    try:
        with wave.open(io.BytesIO(data), "rb") as audio:
            channels, width, rate, frames = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getnframes())
            if audio.getcomptype() != "NONE" or width != 2 or channels not in (1, 2):
                raise ValueError("Use uncompressed 16-bit mono or stereo PCM WAV")
            if not 8000 <= rate <= 48000 or not 0 < frames <= rate * 30:
                raise ValueError("Use 8–48 kHz audio lasting at most 30 seconds")
            if data_sizes[0] % (channels * width):
                raise ValueError("PCM data ends with an incomplete audio frame")
            if len(audio.readframes(frames)) != frames * channels * width:
                raise ValueError("Truncated WAV samples")
    except (wave.Error, EOFError, RuntimeError) as exc:
        raise ValueError("Invalid PCM WAV") from exc
    return {"channels": channels, "sample_rate": rate, "seconds": frames / rate}


class LocalModel:
    def __init__(self, model_dir, factory=None):
        self.model_dir = Path(model_dir).resolve()
        if not self.model_dir.is_dir() or not (self.model_dir / "config.json").is_file():
            raise ValueError("Model directory requires a local config.json and model assets")
        self.factory = factory
        self.model = None
        self.lock = threading.Lock()

    def generate(self, data, tools):
        info = inspect_wav(data)
        with self.lock:
            if self.model is None:
                factory = self.factory
                if factory is None:
                    try:
                        from neudecide import NeuDecide
                    except ImportError as exc:
                        raise RuntimeError("Install requirements-model.txt to enable local inference") from exc
                    factory = NeuDecide
                self.model = factory(str(self.model_dir), variant="q4", threads=1, providers=["CPUExecutionProvider"])
            with tempfile.TemporaryDirectory(prefix="audio-tool-") as directory:
                path = Path(directory) / "command.wav"
                path.write_bytes(data)
                start = time.perf_counter()
                calls = self.model.generate(str(path), tools)
                duration_ms = (time.perf_counter() - start) * 1000
        validate_calls(calls, tools)
        return {"mode": "local NeuDecide ONNX inference", "audio": info,
                "inference_ms": round(duration_ms, 3), "calls": calls, "results": dry_run(calls, tools)}


def run_fixture(name, tools):
    if not isinstance(name, str) or name not in FIXTURES:
        raise ValueError("Unknown fixture")
    calls = FIXTURES[name]["calls"]
    return {"mode": "fixture demonstration — no audio or model inference", "calls": calls,
            "results": dry_run(calls, tools)}
