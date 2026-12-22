"""Local Mandarin recognition and 32 ms speech detection for the robot."""
import os
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parents[1] / "models"


class SenseVoice:
    def __init__(self):
        import sherpa_onnx

        root = MODELS / "hearing"
        model, tokens = root / "model.int8.onnx", root / "tokens.txt"
        if not model.is_file() or not tokens.is_file():
            raise FileNotFoundError(f"Missing SenseVoice weights in {root}")
        self.engine = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model), tokens=str(tokens), language="zh",
            num_threads=3, use_itn=True,
        )

    def transcribe(self, audio):
        stream = self.engine.create_stream()
        stream.accept_waveform(16000, np.asarray(audio, dtype=np.float32))
        self.engine.decode_stream(stream)
        return {"text": stream.result.text}


def load_asr():
    legacy = os.getenv("WALLE_WHISPER_MODEL") or os.getenv("WALL_E_WHISPER_MODEL")
    backend = os.getenv("WALLE_ASR", "whisper" if legacy else "auto").strip().lower()
    if backend not in {"auto", "sensevoice", "whisper"}:
        raise ValueError("WALLE_ASR must be auto, sensevoice or whisper")
    if backend != "whisper":
        try:
            return "sensevoice", SenseVoice()
        except Exception as exc:
            if backend == "sensevoice":
                raise
            print(f"SenseVoice unavailable, using Whisper: {exc}", flush=True)
    import whisper
    name = (legacy or "base").strip().lower()
    if name not in {"base", "small", "medium"}:
        name = "base"
    return name, whisper.load_model(name, device="cpu", download_root=str(MODELS / "whisper"))


class SpeechGate:
    def __init__(self):
        self.model = None
        if os.getenv("WALLE_VAD", "silero").lower() != "energy":
            try:
                import torch
                from silero_vad import load_silero_vad
                self.tensor = torch.from_numpy
                self.model = load_silero_vad(onnx=True)
            except Exception as exc:
                print(f"Silero unavailable, using energy gate: {exc}", flush=True)

    def reset(self):
        if self.model is not None:
            self.model.reset_states()

    def active(self, frame, speaking, ongoing):
        rms = float(np.std(frame))
        if self.model is not None:
            try:
                prob = self.model(self.tensor(frame), 16000).item()
                # Keep the playback echo guard. Hysteresis avoids clipping quiet endings.
                return prob >= (0.30 if ongoing else 0.45) and (not speaking or rms >= 0.011)
            except Exception as exc:
                print(f"Silero failed, using energy gate: {exc}", flush=True)
                self.model = None
        return rms >= (0.011 if speaking else 0.0045)


def frames(items, rate):
    """PortAudio provides fixed 32 ms blocks, rounded down at e.g. 44.1 kHz."""
    from scipy.signal import resample_poly
    for block in items:
        frame = block if rate == 16000 else resample_poly(block, 16000, rate)
        yield frame[:512] if len(frame) >= 512 else np.pad(frame, (0, 512 - len(frame)))
