"""Always-on wake-word voice frontend, emotional TTS, and dh.brain bridge for WALL-E."""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from reply_stream import opening
from speech_context import correct_transcript
from hearing import SpeechGate, frames, load_asr
from motion import Motion
from decision import describe

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dialogue import Conversation, TurnResult, create_mind  # noqa: E402
from wake import (  # noqa: E402
    ACTIVE,
    OFF,
    SLEEP,
    WakeSession,
    collapse_repeats,
    is_emergency_stop,
    is_noise_transcript,
)



WORDS = ("你能听见我说话吗", "现在向左转", "往前走一下，让我看看", "刚才你做了什么")
# Neutral prompt avoids biasing Whisper to hallucinate wake words during background noise.
NEUTRAL_PROMPT = "以下是普通话中文对话。"
# Extra bias only for explicit synthetic/manual tests if desired.
PROMPT = NEUTRAL_PROMPT

# Subtle pace adjustments for macOS `say` when CosyVoice3 instruct isn't active.
_TONE_PACE = {
    "happy": 1.08,
    "angry": 1.12,
    "loud": 1.06,
    "fast": 1.18,
    "sad": 0.88,
    "soft": 0.90,
    "slow": 0.84,
    "whisper": 0.92,
    "neutral": 1.00,
}


def compute_say_rate(prosody: dict | None) -> int:
    """Map dh.brain prosody dict ({rate, tone, ...}) to macOS `say -r` wpm."""
    base_wpm = 190.0
    if not prosody:
        return int(base_wpm)
    rate = float(prosody.get("rate", 1.0) or 1.0)
    tone = str(prosody.get("tone", "neutral") or "neutral")
    try:
        from voice import tone as tone_mod

        rate, _, _ = tone_mod.combine(tone, rate, 1.0, 1.0)
    except Exception:  # noqa: BLE001
        pass
    rate *= _TONE_PACE.get(tone, 1.0)
    return max(125, min(275, round(base_wpm * rate)))


class Brain:
    """Owns the single ASR instance and persistent isolated DigitalHuman mind."""

    def __init__(self, db_path: str | Path | None = None):
        import torch
        torch.set_num_threads(4)
        self.asr_model_name, self.asr = load_asr()
        print(f"Robot ASR: {self.asr_model_name}", flush=True)
        self.mind = create_mind(db_path=db_path)
        self.conversation = Conversation(
            self.mind, start_background=True, owns_store=True
        )
        self._asr_lock = threading.Lock()

    def decode_with_meta(self, audio) -> tuple[str, str]:
        """Decode audio and return (text, quality) where quality is stop/ok/uncertain/reject."""
        if len(audio) < 4000 or np.max(np.abs(audio)) < 0.012 or np.std(audio) < 0.002:
            return "", "reject"
        with self._asr_lock:
            if self.asr_model_name == "sensevoice":
                result = self.asr.transcribe(audio)
            else:
                result = self.asr.transcribe(
                    audio,
                    language="zh",
                    fp16=False,
                    temperature=0,
                    condition_on_previous_text=False,
                    compression_ratio_threshold=2.2,
                    logprob_threshold=-0.8,
                    no_speech_threshold=0.6,
                    initial_prompt=NEUTRAL_PROMPT,
                )
        raw_text = (result.get("text") or "").strip()
        if not raw_text:
            return "", "reject"
        if is_emergency_stop(raw_text):
            return "停", "stop"
        segs = result.get("segments") or []
        avg_lp = float(np.mean([s.get("avg_logprob", 0.0) for s in segs])) if segs else 0.0
        no_sp = float(np.max([s.get("no_speech_prob", 0.0) for s in segs])) if segs else 0.0
        comp_r = float(np.max([s.get("compression_ratio", 0.0) for s in segs])) if segs else 0.0
        if is_noise_transcript(
            raw_text,
            no_speech_prob=no_sp,
            avg_logprob=avg_lp,
            compression_ratio=comp_r,
        ):
            return "", "reject"
        text = collapse_repeats(raw_text).strip()
        if not text:
            return "", "reject"
        if is_emergency_stop(text):
            return "停", "stop"
        if segs and avg_lp < -0.65:
            return text, "uncertain"
        return text, "ok"

    def decode(self, audio) -> str:
        text, quality = self.decode_with_meta(audio)
        if quality == "reject":
            return ""
        return text

    def begin_turn(self, text: str, epoch: int | None = None):
        return self.conversation.begin_turn(text, epoch=epoch)

    def run_turn(self, text: str, previous=None, *, resume=None, epoch: int | None = None) -> TurnResult:
        return self.conversation.run_turn(text, previous=previous, resume=resume, epoch=epoch)

    def hear(self, text: str, previous=None):
        """Backward-compatible synchronous (reply, steps) interface."""
        return self.conversation.respond(text, previous)

    def close(self) -> None:
        self.conversation.close()


def sample(word: str):
    import soundfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "command.wav"
        subprocess.run(
            [
                "say",
                "-v",
                "Tingting",
                "-r",
                "155",
                "-o",
                str(path),
                "--data-format=LEI16@16000",
                "小星，" + word,
            ],
            check=True,
            timeout=6,
        )
        audio, rate = soundfile.read(path, dtype="float32")
        assert rate == 16000 and audio.size
        return audio


def speech_phrases(text):
    """Match the streamed prefix, then group the rest by natural pauses."""
    parts = []
    first = opening(text)
    if first and first != text:
        parts.append(first)
    start = len(first) if parts else 0
    for end, char in enumerate(text[start:], start+1):
        if len(text) - start <= 16 or len(text) - end < 5:
            break
        if char in "。！？；，" and end - start >= (7 if not parts else 10):
            parts.append(text[start:end])
            start = end
    return parts + [text[start:]]


class Voice:
    """Asynchronous voice & mind controller keeping full backward compatibility."""

    def __init__(self, initial_mode: str = "direct", db_path: str | Path | None = None):
        import sounddevice as sd

        self.sd = sd
        self._asr_pool = ThreadPoolExecutor(1, thread_name_prefix="walle-asr")
        self._brain_pool = ThreadPoolExecutor(1, thread_name_prefix="walle-brain")
        self.pool = self._brain_pool
        self.brain = self._brain_pool.submit(self._init_brain, db_path)

        # Legacy public attributes (read directly by test_speech.py & display_sim.py)
        self.stream = None
        self.pending = None
        self.demo = []
        self.status = "Loading ASR + Xiaoxing"
        self.until = 0.0
        self.motion = None
        self.previous = None
        self.speed_scale = 1.0
        self.neck_deg = 0.0
        self.agent_state = "idle"
        self._interrupted_plan: list[tuple] = []
        self._obstacle_info: dict | None = None
        self._pose_snapshot: dict = {"x": 0.0, "z": 0.0, "yaw_deg": 0.0}
        self._last_sim_time = 0.0
        self._events: list[tuple] = []
        self.handsfree = initial_mode != "off"
        self.speaker = None
        self.playing = False
        self.last_loud = None
        self.index = 0
        self.started = 0.0
        self.expires = 0.0
        self.rate = 16000
        self.chunks = []

        # Enhanced always-on wake, barge-in, and dual-pool state
        self._wake = WakeSession(mode=initial_mode, active_window_s=15.0)
        self._capture_gen = 0
        self._asr_queue = deque()  # (future, gen, manual, expires, meta)
        self._brain_future = None
        self._brain_epoch = 0
        self._brain_expires = 0.0
        self._stop_requested = False

        # Continuous mic stream & lightweight VAD ring buffer
        self._bg_stream = None
        self._gate = None
        self._bg_rate = 16000
        self._bg_buf = deque()
        self._bg_lock = threading.Lock()
        self._preroll = deque(maxlen=8)
        self._utt_chunks = []
        self._utt_overlapped = False
        self._utt_spoken = ""
        self._in_speech = False
        self._utt_elapsed = 0.0
        self._utt_last_loud = 0.0
        self._bg_retry_at = 0.0

        # Echo suppression & emotional TTS metadata
        self._last_spoken = ""
        self._spoke_end_t = 0.0
        self._last_prosody = {}
        self._last_route = ""
        self._startup_greet_pending = initial_mode != "off"
        self._proactive_future = None
        self._proactive_epoch = 0
        self._use_cosyvoice = os.environ.get("WALLE_TTS", "cosyvoice").lower() == "cosyvoice"
        self._cosy_tts = None
        self._cosy_lock = threading.Lock()
        self._tts_play_lock = threading.Lock()
        self._tts_token = 0
        if self._use_cosyvoice and initial_mode != "off" and os.getenv("WALLE_PRELOAD", "1") != "0":
            threading.Thread(target=self._preload_voice, name="walle-tts-warm", daemon=True).start()

    def _load_voice(self):
        # Caller holds _cosy_lock, including when first reply races warm-up.
        if self._cosy_tts is None:
            from voice.tts_mac import TTS, model_ready
            if not model_ready():
                raise RuntimeError("CosyVoice model missing")
            self._cosy_tts = TTS(robot=True)

    def _preload_voice(self):
        try:
            with self._cosy_lock:
                self._load_voice()
        except Exception as exc:
            print(f"[CosyVoice preload] {exc}", flush=True)

    # ------------------------------------------------ internal safe getters
    def _ensure_wake(self) -> WakeSession:
        wake = getattr(self, "_wake", None)
        if wake is None:
            wake = WakeSession(mode="wake" if self.handsfree else "off")
            self._wake = wake
        return wake

    def _bump_capture_gen(self) -> int:
        gen = getattr(self, "_capture_gen", 0) + 1
        self._capture_gen = gen
        return gen

    def _conv(self):
        if self.brain.done() and not self.brain.exception():
            conv = getattr(self.brain.result(), "conversation", None)
            if isinstance(conv, Conversation):
                return conv
        return None

    def _bump_epoch(self) -> int:
        conv = self._conv()
        if conv is not None:
            return conv.bump_epoch()
        return 0

    def _epoch_now(self) -> int:
        conv = self._conv()
        if conv is not None:
            return conv.epoch_now()
        return 0

    # ------------------------------------------------ TTS with prosody
    def _stop_speaker(self) -> None:
        play_lock = getattr(self, "_tts_play_lock", None)
        def _do_stop():
            self._tts_token = getattr(self, "_tts_token", 0) + 1
            cosy = getattr(self, "_cosy_tts", None)
            if cosy is not None:
                try:
                    cosy.stop()
                except Exception:  # noqa: BLE001
                    pass
            if self.speaker is not None:
                try:
                    if self.speaker.poll() is None:
                        self.speaker.terminate()
                except OSError:
                    pass
                self.speaker = None
                self._spoke_end_t = time.monotonic()
            if self.playing:
                try:
                    self.sd.stop()
                except Exception:  # noqa: BLE001
                    pass
                self.playing = False

        if play_lock is not None:
            with play_lock:
                _do_stop()
        else:
            _do_stop()

    def speak(self, reply: str, prosody: dict | None = None, epoch: int | None = None) -> None:
        if not reply:
            return
        if epoch is not None and self._conv() is not None and epoch != self._epoch_now():
            return
        self._stop_speaker()
        clean = str(reply)[:200]
        self._last_spoken = clean
        if prosody is not None:
            self._last_prosody = dict(prosody)
        wpm = compute_say_rate(prosody)
        tone = (prosody or {}).get("tone", "neutral")
        backend = "CosyVoice3" if getattr(self, "_use_cosyvoice", False) else f"Tingting {wpm}wpm"
        print(f"小星 [{tone}|{backend}] {clean}", flush=True)

        if getattr(self, "_use_cosyvoice", False):
            token = self._tts_token
            threading.Thread(
                target=self._speak_cosyvoice,
                args=(clean, prosody or {}, epoch, token),
                daemon=True,
            ).start()
            return
        try:
            self.speaker = subprocess.Popen(["say", "-v", "Tingting", "-r", str(wpm), " " + clean])
        except OSError:
            self.status = "Speech output unavailable"

    def _preview_phrase(self, phrase, prosody, epoch):
        # Warm the same tone-specific raw audio cache used by validated playback.
        # Never call speak(), interrupt playback, or dispatch actions from the stream.
        def prepare():
            with self._cosy_lock:
                if epoch != self._epoch_now() or self._cosy_tts is None:
                    return
                try:
                    self._render_phrase(phrase, prosody)
                except Exception as exc:
                    print(f"[TTS preview skipped] {type(exc).__name__}", flush=True)
        threading.Thread(target=prepare, name="walle-preview", daemon=True).start()

    def _render_phrase(self, text, prosody):
        return self._cosy_tts.render(
            text, rate=prosody.get("rate", 1.0), pitch=prosody.get("pitch", 1.0),
            energy=prosody.get("energy", 1.0), tone=prosody.get("tone", "neutral"),
        )

    def _speak_cosyvoice(self, text: str, prosody: dict, epoch: int | None, token: int) -> None:
        start = time.monotonic()
        started = False

        def current():
            return token == self._tts_token and (
                epoch is None or self._conv() is None or epoch == self._epoch_now()
            )

        def wait_for_playback():
            while current():
                stream = self.sd.get_stream()
                if stream is None or not stream.active:
                    return True
                time.sleep(0.015)
            with self._tts_play_lock:
                if token == self._tts_token:
                    self.sd.stop()
            return False

        try:
            parts = speech_phrases(text)
            for index, part in enumerate(parts):
                with self._cosy_lock:
                    if not current():
                        return
                    self._load_voice()
                    if not current():
                        return
                    audio, sr = self._render_phrase(part, prosody)
                # Generate the next phrase during playback, never overlap speech.
                if started and not wait_for_playback():
                    return
                if not started:
                    # Trim at most 300 ms of initial silence; leave quiet speech and breaths.
                    voiced = np.flatnonzero(np.abs(audio[:int(sr * .35)]) > .001)
                    if voiced.size:
                        audio = audio[max(0, voiced[0] - int(sr * .05)):]
                if index == len(parts) - 1:
                    audio = np.pad(audio, (0, int(sr * 0.3)))
                with self._tts_play_lock:
                    if not current():
                        return
                    self.playing = True
                    self.sd.play(audio, sr)
                    if not started:
                        print(f"[TTS → play] {time.monotonic() - start:.3f}s", flush=True)
                    started = True
            wait_for_playback()
        except Exception as exc:  # noqa: BLE001
            if started:
                print(f"[CosyVoice interrupted] {exc}", flush=True)
                wait_for_playback()
                return
            print(f"[CosyVoice fallback -> say] {type(exc).__name__}: {exc}", flush=True)
            if token == self._tts_token and (
                epoch is None or self._conv() is None or epoch == self._epoch_now()
            ):
                try:
                    wpm = compute_say_rate(prosody)
                    self.speaker = subprocess.Popen(["say", "-v", "Tingting", "-r", str(wpm), " " + text])
                except OSError:
                    pass
        finally:
            if token == self._tts_token:
                self.playing = False
                self._spoke_end_t = time.monotonic()

    def is_speaking(self) -> bool:
        return (self.speaker is not None and self.speaker.poll() is None) or bool(self.playing)

    # ------------------------------------------------ mode & interruption
    def listen_mode(self) -> str:
        return self._ensure_wake().mode

    def wake_state(self, now: float | None = None) -> str:
        return self._ensure_wake().state(now)

    def cycle_mode(self) -> str:
        wake = self._ensure_wake()
        mode = wake.cycle_mode()
        self._stop_tasks_only()
        self.handsfree = mode != "off"
        if mode == "off":
            self._close_bg_stream()
            self.status = "Mode: OFF (V to talk)"
        elif mode == "direct":
            self._ensure_bg_stream()
            self.status = "Mode: DIRECT listening"
        else:
            self._ensure_bg_stream()
            self.status = "WAKE: SLEEP (say 小星 / 瓦力)"
        return mode

    def set_listen_mode(self, mode: str) -> str:
        """Switch listen mode by voice without aborting the remaining plan."""
        wake = self._ensure_wake()
        if wake.mode == mode:
            return mode
        wake.set_mode(mode)
        self.handsfree = mode != "off"
        if mode == "off":
            self._close_bg_stream()
        else:
            self._ensure_bg_stream()
            if mode == "wake":
                wake.activate(time.monotonic())
        return mode

    def pop_events(self) -> list[tuple]:
        """Non-motion control events (camera/env/teleport...) for the host loop."""
        events = getattr(self, "_events", None)
        if not events:
            return []
        self._events = []
        return events

    def _init_brain(self, db_path: str | Path | None = None):
        b = Brain(db_path)
        conv = getattr(b, "conversation", None)
        if conv is not None and conv.llm.configured():
            try:
                conv.llm.prepare_client(timeout=15)
            except Exception as exc:
                print(f"[LLM client preload] {type(exc).__name__}", flush=True)
        if conv is not None:
            conv.state_provider = self.live_state
        return b

    def update_pose(self, x: float, z: float, yaw_deg: float, sim_time: float = 0.0) -> None:
        self._pose_snapshot = {
            "x": round(float(x), 2),
            "z": round(float(z), 2),
            "yaw_deg": round(float(yaw_deg), 1),
        }
        self._last_sim_time = float(sim_time)

    def neck_rad(self) -> float:
        motion = self.motion
        if motion is not None and hasattr(motion, "neck_rad"):
            self.neck_deg = float(getattr(motion, "neck_deg", self.neck_deg))
            return float(motion.neck_rad())
        return math.radians(float(getattr(self, "neck_deg", 0.0)))

    def live_state(self) -> dict:
        motion = self.motion
        pose = getattr(self, "_pose_snapshot", {"x": 0.0, "z": 0.0, "yaw_deg": 0.0})
        if motion is not None and hasattr(motion, "snapshot"):
            ms = motion.snapshot(None)
            state = "moving"
        else:
            ms = {
                "action": "idle",
                "target": None,
                "travelled": 0.0,
                "remaining": 0.0,
                "speed_multiplier": round(float(getattr(self, "speed_scale", 1.0)), 2),
                "default_speed": round(float(getattr(self, "speed_scale", 1.0)), 2),
                "neck_deg": round(float(getattr(self, "neck_deg", 0.0)), 1),
            }
            state = getattr(self, "agent_state", "idle")
        return {
            "state": state,
            "position": {"x": pose.get("x", 0.0), "z": pose.get("z", 0.0)},
            "heading_deg": pose.get("yaw_deg", 0.0),
            "listen_mode": self.listen_mode(),
            "obstacle": getattr(self, "_obstacle_info", None),
            **ms,
        }

    def drive_speed(self) -> float:
        """Wheel-speed multiplier for the active voice motion step."""
        motion = self.motion
        return float(getattr(motion, "speed", 1.0)) if motion is not None else 1.0

    def _stop_tasks_only(self, *, request_stop: bool = True) -> None:
        self._bump_capture_gen()
        self._bump_epoch()
        self._stop_speaker()
        self.demo = []
        self.until = 0.0
        self.motion = None
        if self.pending:
            self.pending.cancel()
            self.pending = None
        asr_q = getattr(self, "_asr_queue", None)
        if asr_q is not None:
            for fut, *_ in asr_q:
                fut.cancel()
            asr_q.clear()
        if getattr(self, "_brain_future", None):
            self._brain_future.cancel()
            self._brain_future = None
        if getattr(self, "_proactive_future", None):
            self._proactive_future.cancel()
            self._proactive_future = None
        if self.stream:
            self.stream.close()
            self.stream = None
        # Flush stale buffered audio so old pre-stop chunks can never re-trigger after stop.
        if hasattr(self, "_bg_buf") and hasattr(self, "_bg_lock"):
            with self._bg_lock:
                self._bg_buf.clear()
        if hasattr(self, "_preroll"):
            self._preroll.clear()
        if getattr(self, "_gate", None) is not None:
            self._gate.reset()
        self._reset_utt()
        if request_stop:
            self._stop_requested = True

    def emergency_stop(self) -> None:
        """Space key / voice stop: brake immediately and abort old turn, keeping listen mode."""
        self._stop_tasks_only(request_stop=True)
        self.agent_state = "stopped"
        if self._ensure_wake().mode == "wake":
            self._ensure_wake().activate(time.monotonic())
        self.status = "STOPPED"

    def report_obstacle(self, d=None, message: str | None = None) -> None:
        """Stop motion on collision, record remaining plan, speak once and wait for user reply."""
        motion = self.motion
        rem_plan = []
        snap = {}
        if motion is not None:
            if hasattr(motion, "remaining_plan") and d is not None:
                rem_plan = motion.remaining_plan(d)
            if hasattr(motion, "snapshot"):
                snap = motion.snapshot(d)
        self._stop_tasks_only(request_stop=True)
        self._interrupted_plan = list(rem_plan)
        self.agent_state = "waiting_for_reply"
        travelled = snap.get("travelled", 0.0) if snap else 0.0
        remaining = snap.get("remaining", 0.0) if snap else 0.0
        action = snap.get("action", "") if snap else ""
        self._obstacle_info = {
            "action": action,
            "travelled_m": round(float(travelled), 2),
            "remaining_m": round(float(remaining), 2),
        }
        if message is None:
            if action in ("forward", "back") and snap.get("target"):
                message = (
                    f"哎呀，前面碰到障碍了，我已经停下来了。"
                    f"走了{travelled:.1f}米，还剩{remaining:.1f}米。接下来怎么走？"
                )
            else:
                message = "哎呀，前面碰到障碍了，我已经停下来了。你希望我接下来往哪边走？"
        wake = self._ensure_wake()
        if wake.mode in ("wake", "direct"):
            wake.activate(time.monotonic())
        self.status = "碰到障碍，等待回复"
        conv = self._conv()
        prosody = None
        if conv is not None:
            try:
                conv.turns.append(f"小星：{message}")
            except Exception:  # noqa: BLE001
                pass
            try:
                prosody = conv.current_prosody()
            except Exception:  # noqa: BLE001
                prosody = None
        self.speak(message, prosody=prosody)

    def cancel(self) -> None:
        """Full cancel (preserves test_speech.py contract: sets handsfree=False, poll returns None)."""
        self.handsfree = False
        if hasattr(self, "_wake") and self._wake is not None:
            self._wake.set_mode("off")
        self._close_bg_stream()
        self._stop_tasks_only(request_stop=False)
        self.status = "Ready"

    def start_demo(self) -> None:
        saved_mode = self._ensure_wake().mode
        self._stop_tasks_only()
        self._ensure_wake().set_mode(saved_mode)
        self.handsfree = saved_mode != "off"
        self.demo = list(WORDS)
        self.until = time.monotonic() + 0.6

    # ------------------------------------------------ audio input
    def _find_input_device(self):
        devices = self.sd.query_devices()
        return next(
            (i for i, x in enumerate(devices) if x["max_input_channels"] and "macbook" in x["name"].lower()),
            None,
        )

    def _reset_utt(self) -> None:
        if hasattr(self, "_utt_chunks"):
            self._utt_chunks.clear()
        self._utt_overlapped = False
        self._utt_spoken = ""
        self._in_speech = False
        self._utt_elapsed = 0.0
        self._utt_last_loud = 0.0

    def _ensure_bg_stream(self) -> None:
        if self._bg_stream is not None or self.stream is not None:
            return
        if self._ensure_wake().mode == "off":
            return
        now = time.monotonic()
        if now < getattr(self, "_bg_retry_at", 0.0):
            return
        stream = None
        try:
            device = self._find_input_device()
            info = self.sd.query_devices(device, kind="input")
            rate = int(info["default_samplerate"])
            if getattr(self, "_gate", None) is None:
                self._gate = SpeechGate()
                print("Robot VAD:", "silero" if self._gate.model is not None else "energy", flush=True)
            buf = self._bg_buf
            lock = self._bg_lock

            def _cb(data, *_):
                chunk = data[:, 0].copy()
                with lock:
                    buf.append(chunk)
                    if len(buf) > 200:
                        buf.popleft()

            stream = self.sd.InputStream(
                device=device,
                samplerate=rate,
                blocksize=int(rate * 0.032),
                channels=1,
                dtype="float32",
                callback=_cb,
            )
            stream.start()
            self._bg_rate = rate
            self._bg_stream = stream
            print(f"Always-on mic ready: {info['name']} ({self._bg_rate} Hz)", flush=True)
        except Exception as exc:  # noqa: BLE001
            if stream is not None:
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
            self._bg_stream = None
            self._bg_retry_at = now + 5.0
            print(f"Always-on mic error: {exc}", flush=True)
            self.status = "Microphone unavailable"

    def _close_bg_stream(self) -> None:
        s = getattr(self, "_bg_stream", None)
        if s is not None:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass
            self._bg_stream = None
        if hasattr(self, "_bg_buf"):
            with self._bg_lock:
                self._bg_buf.clear()
        if hasattr(self, "_preroll"):
            self._preroll.clear()
        if getattr(self, "_gate", None) is not None:
            self._gate.reset()
        self._reset_utt()

    def _drain_bg_vad(self, now: float) -> None:
        if self._bg_stream is None or self.stream is not None:
            return
        with self._bg_lock:
            if not self._bg_buf:
                return
            items = list(self._bg_buf)
            self._bg_buf.clear()

        speaking = self.is_speaking()
        in_echo_tail = speaking or (now - getattr(self, "_spoke_end_t", 0.0) < 2.0)
        # Use audio time even when several callbacks arrive in one simulation tick.
        silence_limit = 0.512 if self._gate.model is not None else 0.90
        if speaking or self.motion is not None:
            silence_limit = 0.48
        for chunk in frames(items, self._bg_rate):
            self._utt_elapsed += 0.032
            if self._gate.active(chunk, speaking, self._in_speech):
                if not self._in_speech:
                    self._in_speech = True
                    self._utt_elapsed = 0.0
                    self._utt_chunks = list(self._preroll)
                    self._preroll.clear()
                    self._utt_overlapped = in_echo_tail
                    self._utt_spoken = getattr(self, "_last_spoken", "") if in_echo_tail else ""
                elif in_echo_tail:
                    self._utt_overlapped = True
                    if getattr(self, "_last_spoken", ""):
                        self._utt_spoken = self._last_spoken
                self._utt_last_loud = self._utt_elapsed
                self._utt_chunks.append(chunk)
            elif self._in_speech:
                self._utt_chunks.append(chunk)
                if in_echo_tail:
                    self._utt_overlapped = True
                    if getattr(self, "_last_spoken", ""):
                        self._utt_spoken = self._last_spoken
            else:
                self._preroll.append(chunk)

            if self._in_speech and (self._utt_elapsed - self._utt_last_loud >= silence_limit or self._utt_elapsed >= 20.0):
                audio = np.concatenate(self._utt_chunks) if self._utt_chunks else np.zeros(0)
                meta = {
                    "spoken": self._utt_spoken or (getattr(self, "_last_spoken", "") if in_echo_tail else ""),
                    "overlapped": bool(self._utt_overlapped or in_echo_tail),
                    "end_t": now,
                    "last_spoke_end_t": getattr(self, "_spoke_end_t", 0.0),
                }
                self._reset_utt()
                if len(audio) >= 16000 * 0.25:
                    self._submit_audio(audio, 16000, manual=False, meta=meta)

    def press(self, auto: bool = False) -> None:
        """Manual V press (push-to-talk / tap-to-talk) interrupts current task."""
        if not auto:
            saved_mode = self._ensure_wake().mode
            self._stop_tasks_only()
            self._close_bg_stream()
            self._ensure_wake().set_mode(saved_mode)
            self.handsfree = saved_mode != "off"
        self.last_loud = None
        self.index = 0
        self.chunks = []
        chunks = self.chunks
        try:
            device = self._find_input_device()
            info = self.sd.query_devices(device, kind="input")
            self.rate = int(info["default_samplerate"])
            print("V down", info["name"], self.rate, flush=True)
            self.stream = self.sd.InputStream(
                device=device,
                samplerate=self.rate,
                channels=1,
                dtype="float32",
                callback=lambda data, *_: chunks.append(data[:, 0].copy()),
            )
            self.stream.start()
            self.started = time.monotonic()
            self.status = "Listening (manual)"
        except Exception as exc:  # noqa: BLE001
            self.emergency_stop()
            print(exc, flush=True)
            self.status = "Microphone unavailable"

    def release(self) -> None:
        if not self.stream:
            return
        self.stream.close()
        self.stream = None
        audio = np.concatenate(self.chunks) if self.chunks else np.zeros(0)
        self.chunks = []
        print(
            "V up",
            round(len(audio) / self.rate, 2),
            "s peak",
            round(float(np.max(np.abs(audio), initial=0)), 4),
            flush=True,
        )
        if len(audio) < self.rate * 0.25:
            self.status = "Too short - hold V while speaking"
            return
        self._submit_audio(audio, self.rate, manual=True)

    def _submit_audio(self, raw_audio, rate: int, *, manual: bool, meta: dict | None = None) -> None:
        from scipy.signal import resample_poly

        audio = resample_poly(raw_audio, 16000, rate)
        peak = float(np.max(np.abs(audio), initial=0))
        if peak < 0.001 or float(np.std(audio)) < 0.00015:
            if manual:
                self.status = "No mic signal"
            return
        norm = audio * min(12.0, 0.85 / peak)
        self.submit(norm, manual=manual, meta=meta)

    def submit(self, audio, manual: bool = True, meta: dict | None = None) -> None:
        # Do NOT bump capture_gen here: a new background chunk must not drop a pending "停".
        gen = getattr(self, "_capture_gen", 0)
        asr_q = getattr(self, "_asr_queue", None)
        if asr_q is None:
            asr_q = deque()
            self._asr_queue = asr_q
        # Bound queue depth to avoid unbounded ASR backlog while preserving latest/manual inputs.
        while len(asr_q) >= 4:
            old_fut, *_ = asr_q.popleft()
            old_fut.cancel()
        def _run_asr():
            b = self.brain.result()
            if hasattr(b, "decode_with_meta"):
                return b.decode_with_meta(audio)
            return b.decode(audio), "ok"

        fut = self._asr_pool.submit(_run_asr)
        asr_q.append((fut, gen, manual, time.monotonic() + 12.0, meta or {}))
        if manual or self._ensure_wake().state() == ACTIVE:
            self.status = "Recognizing..."

    def synthetic(self, word: str) -> str:
        audio = sample(word)
        try:
            self.sd.play(audio, 16000, blocking=True)
        except Exception as exc:  # noqa: BLE001
            print("Playback failed:", exc, flush=True)
        return self.brain.result().decode(audio)

    # ------------------------------------------------ brain submission
    def _dispatch_turn(self, text: str, now: float) -> None:
        brain = self.brain.result()
        ep = self._bump_epoch()
        st = brain.begin_turn(text, epoch=ep)
        if self._use_cosyvoice and os.getenv("WALLE_STREAM", "1") != "0":
            st["voice_preview"] = self._preview_phrase
        self._brain_epoch = ep
        self._brain_expires = now + 24.0
        prev = self.previous
        self._brain_future = self._brain_pool.submit(
            lambda: brain.run_turn(text, previous=prev, resume=st, epoch=ep)
        )
        self.status = "Thinking | dh.brain"

    def _handle_decoded_text(
        self,
        text: str,
        *,
        manual: bool,
        now: float,
        meta: dict | None = None,
        quality: str = "ok",
    ) -> None:
        wake = self._ensure_wake()
        # Emergency stops always pass immediately regardless of confidence score.
        if quality == "stop" or is_emergency_stop(text):
            print(f"[VOICE STOP] {text}", flush=True)
            self.emergency_stop()
            conv = self._conv()
            if conv is not None:
                self._brain_pool.submit(conv.record_stop, text)
            self.speak("好，停下了。", epoch=self._epoch_now())
            self.status = "STOPPED (voice)"
            return
        # Guard emotion & memory from low-confidence ASR garble.
        if quality in ("reject", "uncertain") and not manual:
            print(f"[ASR {quality}] {text}", flush=True)
            return
        # Use capture-time echo state when available so slow ASR cannot bypass echo suppression.
        if meta:
            speaking = bool(meta.get("overlapped", False))
            last_spoken = str(meta.get("spoken") or "")
            since_end = max(0.0, float(meta.get("end_t", now)) - float(meta.get("last_spoke_end_t", 0.0)))
        else:
            speaking = self.is_speaking()
            last_spoken = getattr(self, "_last_spoken", "")
            since_end = now - getattr(self, "_spoke_end_t", 0.0)
        busy = (self._brain_future is not None) or (self.motion is not None)

        ev = wake.route_text(
            text,
            now,
            manual=manual,
            last_spoken=last_spoken,
            speaking=speaking,
            since_end=since_end,
            busy=busy,
        )
        if ev.kind == "ignore":
            return
        if ev.kind == "echo":
            print(f"[echo ignored] {ev.text}", flush=True)
            return
        if ev.kind == "stop":
            print(f"[VOICE STOP] {ev.text}", flush=True)
            self.emergency_stop()
            conv = self._conv()
            if conv is not None:
                self._brain_pool.submit(conv.record_stop, ev.text)
            self.speak("好，停下了。", epoch=self._epoch_now())
            self.status = "STOPPED (voice)"
            return
        if ev.kind == "wake_ack":
            print(f"[WAKE] {text}", flush=True)
            # Barge-in stop current speech/motion when woken.
            self._stop_tasks_only()
            wake.activate(now)
            conv = self._conv()
            pros = conv.last_prosody if conv else {}
            self.speak("在呢。", prosody=pros, epoch=self._epoch_now())
            self.status = "WAKE: ACTIVE"
            return

        # ev.kind == "turn"
        print(f"ASR [{wake.state(now)}] {ev.text}", flush=True)
        # Barge-in interrupts old speech/LLM immediately, but keeps chassis motion running
        # so chatting, status queries, or speed adjustments don't kill an ongoing walk.
        self._stop_speaker()
        if self._brain_future is not None:
            self._brain_future.cancel()
            self._brain_future = None
        conv = self._conv()
        text = correct_transcript(ev.text, conv.turns) if conv is not None else ev.text
        if text != ev.text:
            print(f"[ASR corrected] {text}", flush=True)
        self._dispatch_turn(text, now)

    # ------------------------------------------------ main poll (GLFW thread)
    def _poll_legacy_pending(self, now: float):
        """Exact legacy pending handling required by unit tests (Voice.__new__)."""
        if now >= self.expires:
            self.cancel()
            self.status = "Expired"
            return "stop"
        if self.pending.done():
            task, self.pending = self.pending, None
            try:
                result = task.result()
                if isinstance(result, str):
                    self.playing = False
                    if not result:
                        self.status = "No speech"
                        return "stop"
                    if getattr(self, "_demo_active", False):
                        self._demo_active = False
                        self._handle_decoded_text(result, manual=True, now=now)
                        return "stop"
                    print("ASR", result, flush=True)
                    self.status = "Thinking | dh.brain"
                    self.pending = self._brain_pool.submit(self.brain.result().hear, result, self.previous)
                    self.expires = now + 22
                    return "stop"
                reply, action = result
                print("Validated plan", action, flush=True)
                self.speak(reply)
            except Exception as exc:  # noqa: BLE001
                print("Conversation error", type(exc).__name__, flush=True)
                self.cancel()
                self.speak("这次没有得到有效回复，我先停下。")
                self.status = "Recognition failed"
                return "stop"
            if not action or action[0][0] == "stop":
                self.status = "Speaking"
                self.until = now + 0.6
                return "stop"
            self.motion = Motion(action, speed=getattr(self, "speed_scale", 1.0))
            self.status = " > ".join(describe(s) for s in action)
            return "stop"
        return None

    def poll(self):
        now = time.monotonic()
        ret = "stop" if getattr(self, "_stop_requested", False) else None
        self._stop_requested = False

        # Reap finished `say` subprocess and refresh active listening window *after* speaking ends.
        if self.speaker is not None:
            result = self.speaker.poll()
            if result is not None:
                print("Speech output exit", result, flush=True)
                self.speaker = None
                self._spoke_end_t = now
                self.until = now + 0.5
                if getattr(self, "_wake", None) and self._wake.mode == "wake" and self.motion is None:
                    self._wake.activate(now)

        # Manual V stream readout
        if self.stream and self.chunks:
            peak = max(float(np.max(np.abs(a))) for a in self.chunks[-5:])
            self.status = f"Listening | MIC {peak:.4f} | {now - self.started:.1f}s"
            if now - self.started > 10:
                self.release()

        if self.brain.done() and self.brain.exception():
            self.status = "Brain failed: check console"
            return ret

        if not self.brain.done():
            return ret

        if self.status.startswith("Loading"):
            wake = self._ensure_wake()
            if wake.mode == "direct":
                self.status = "DIRECT listening"
            elif wake.mode == "wake":
                self.status = "WAKE: SLEEP (say 小星 / 瓦力)"
            else:
                self.status = "Ready"

        # Legacy path (supports Voice.__new__(Voice) tests and synthetic demo)
        if self.pending:
            if self.motion or self.stream or self.speaker is not None:
                return ret
            return self._poll_legacy_pending(now) or ret

        # Check bare wake-word mode without touching test_speech.py's Voice.__new__
        if not hasattr(self, "_asr_queue"):
            return ret

        # Ensure always-on background mic is alive whenever wake/direct mode is enabled
        wake = getattr(self, "_wake", None)
        if wake is not None:
            if wake.mode != "off" and self.stream is None and not self.demo:
                self._ensure_bg_stream()
            self._drain_bg_vad(now)

        # Drain bounded ASR FIFO queue in order (never drops a queued emergency stop on new noise)
        asr_q = getattr(self, "_asr_queue", None)
        while asr_q:
            fut, gen, manual, expires, meta = asr_q[0]
            if gen != getattr(self, "_capture_gen", 0):
                asr_q.popleft()
                continue
            if now >= expires:
                asr_q.popleft()
                if manual:
                    self.status = "ASR timeout"
                continue
            if not fut.done():
                break
            asr_q.popleft()
            try:
                raw_out = fut.result()
                if isinstance(raw_out, tuple) and len(raw_out) == 2:
                    text, quality = raw_out
                else:
                    text, quality = raw_out, "ok"
            except Exception as exc:  # noqa: BLE001
                print(f"ASR error: {type(exc).__name__}", flush=True)
                text, quality = "", "reject"
            if text:
                self._handle_decoded_text(
                    text, manual=manual, now=now, meta=meta, quality=quality
                )
                if getattr(self, "_stop_requested", False):
                    self._stop_requested = False
                    return "stop"
            elif manual:
                self.status = "No speech"

        # Drain Brain worker
        brain_f = getattr(self, "_brain_future", None)
        if brain_f is not None:
            if now >= self._brain_expires:
                self._brain_future = None
                self._bump_epoch()
                self.motion = None
                self.status = "Brain timeout"
                self.speak("思考超时了，我先停下。")
                return "stop"
            if brain_f.done():
                self._brain_future = None
                ep = self._brain_epoch
                try:
                    res: TurnResult = brain_f.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"Conversation error {type(exc).__name__}: {exc}", flush=True)
                    self.motion = None
                    self.speak("这次没有得到有效回复，我先停下。", epoch=self._epoch_now())
                    self.status = "Conversation failed"
                    return "stop"
                if res.dropped or ep != self._epoch_now():
                    return ret
                if res.error:
                    print(f"Plan error: {res.error}", flush=True)
                    self.motion = None
                    self.speak("这次没有得到有效回复，我先停下。", epoch=ep)
                    self.status = "Plan rejected"
                    return "stop"

                action = list(res.steps)
                print(f"[{res.route}/{res.leg}] mood={res.mood} plan={action}", flush=True)
                self.speak(res.reply, prosody=res.prosody, epoch=ep)
                if wake is not None and wake.mode == "wake":
                    wake.activate(now)
                if not action:
                    # Pure chat: keep active motion running.
                    if self.motion is None:
                        self.status = "Speaking"
                        self.until = now + 0.6
                    return ret
                if action[0][0] == "stop":
                    self.motion = None
                    self._interrupted_plan = []
                    self.agent_state = "stopped"
                    self.status = "STOPPED"
                    return "stop"
                inline_only = all(
                    s[0] in ("speed", "adjust_speed", "pan", "look_around", "listen", "status")
                    for s in action
                )
                if self.motion is not None and inline_only:
                    for s in action:
                        act, val = s[0], s[1]
                        if act == "speed":
                            self.speed_scale = float(val)
                            self.motion.default_speed = float(val)
                        elif act == "adjust_speed":
                            self.motion.adjust_speed(float(val), getattr(self, "_last_sim_time", None))
                        elif act == "pan":
                            self.neck_deg = float(val)
                            self.motion.neck_deg = float(val)
                        elif act == "listen":
                            try:
                                self.set_listen_mode(str(val))
                            except Exception:  # noqa: BLE001
                                pass
                    return ret
                # Expand explicit resume into previously interrupted plan.
                expanded: list[tuple] = []
                for s in action:
                    if s[0] == "resume":
                        expanded.extend(self._interrupted_plan)
                        self._interrupted_plan = []
                    elif s[0] != "status":
                        expanded.append(s)
                if not expanded:
                    if self.motion is None:
                        self.status = "Speaking"
                        self.until = now + 0.6
                    return ret
                self._obstacle_info = None
                self.agent_state = "moving"
                self.motion = Motion(expanded, speed=getattr(self, "speed_scale", 1.0), neck_deg=getattr(self, "neck_deg", 0.0))
                self.status = " > ".join(describe(s) for s in expanded)
                return "stop"

        # Proactive greeting on startup (once, only when not OFF and not running demo)
        conv = self._conv()
        if (
            conv is not None
            and wake is not None
            and wake.mode != "off"
            and getattr(self, "_startup_greet_pending", False)
            and not self.demo
            and not self.is_speaking()
            and self.stream is None
            and self._brain_future is None
        ):
            self._startup_greet_pending = False
            greet = conv.build_startup_greeting()
            if greet is not None:
                text_g, pros_g = greet
                self.speak(text_g, prosody=pros_g, epoch=self._epoch_now())
                if wake.mode == "wake":
                    wake.activate(now)
                self.status = "Greeting"
                return ret

        # Drain proactive wander utterance future (never moves robot, opens 15s reply window)
        pro_f = getattr(self, "_proactive_future", None)
        if pro_f is not None and pro_f.done():
            self._proactive_future = None
            pro_ep = getattr(self, "_proactive_epoch", 0)
            try:
                out_pro = pro_f.result()
            except Exception:  # noqa: BLE001
                out_pro = None
            if (
                out_pro is not None
                and pro_ep == self._epoch_now()
                and wake is not None
                and wake.mode != "off"
                and self._brain_future is None
                and self.motion is None
                and not self.is_speaking()
            ):
                text_p, pros_p = out_pro
                self.speak(text_p, prosody=pros_p, epoch=pro_ep)
                if wake.mode == "wake":
                    wake.activate(now)
                self.status = "Speaking (proactive)"
                self.until = now + 0.6

        # Trigger proactive speech when idle wander produces a fresh association
        if (
            conv is not None
            and wake is not None
            and wake.mode != "off"
            and getattr(self, "_proactive_future", None) is None
            and self._brain_future is None
            and self.motion is None
            and not self.is_speaking()
            and self.stream is None
            and not self.demo
        ):
            item = conv.pop_proactive()
            if item is not None and item.get("kind") == "wander":
                ep = self._epoch_now()
                self._proactive_epoch = ep
                thought = item["content"]
                self._proactive_future = self._brain_pool.submit(
                    lambda: conv.compose_proactive(thought, epoch=ep)
                )

        # Synthetic voice demo queue
        if self.demo and not self.motion and not self.is_speaking() and now >= self.until + 0.4:
            self.status = "Synthetic voice test"
            self.playing = True
            self._demo_active = True
            self.pending = self._asr_pool.submit(self.synthetic, self.demo.pop(0))
            self.expires = now + 15.0
            return ret

        # Update idle HUD status
        if wake is not None and self._brain_future is None and self.motion is None and not self.is_speaking() and self.stream is None:
            if wake.mode == "wake":
                st = wake.state(now)
                if st == ACTIVE:
                    rem = int(wake.remaining(now))
                    self.status = f"WAKE: ACTIVE ({rem}s)"
                else:
                    self.status = "WAKE: SLEEP (say 小星 / 瓦力)"
            elif wake.mode == "direct":
                self.status = "DIRECT listening"
            elif self.status == "Speaking":
                self.status = "Ready"
        elif self.status == "Speaking" and self.speaker is None and not self.playing:
            self.status = "Ready"

        if getattr(self, "_stop_requested", False):
            self._stop_requested = False
            return "stop"
        return ret

    def advance(self, d):
        motion = self.motion
        cmd = motion.step(d)
        events = motion.pop_events() if hasattr(motion, "pop_events") else []
        for ev in events:
            if ev[0] == "speed":
                self.speed_scale = float(ev[1])
            elif ev[0] == "pan":
                self.neck_deg = float(ev[1])
            elif ev[0] in ("look_around", "status"):
                pass
            elif ev[0] == "listen":
                try:
                    self.set_listen_mode(str(ev[1]))
                except Exception:  # noqa: BLE001
                    pass
            else:
                self._events = list(getattr(self, "_events", []) or []) + [ev]
        if motion.finished:
            self.previous = motion.finished
        if cmd is None:
            self.motion = None
            if getattr(self, "agent_state", "") == "moving":
                self.agent_state = "idle"
            now = time.monotonic()
            self.until = now
            # Refresh continuous dialogue window after motion finishes.
            wake = getattr(self, "_wake", None)
            if wake is not None and wake.mode == "wake":
                wake.activate(now)
            self.status = "Ready"
            return "stop"
        return cmd

    def close(self) -> None:
        self.cancel()
        # Drain pools before closing SQLite so in-flight brain/LateExtractor cannot hit a closed DB.
        if hasattr(self, "_asr_pool"):
            self._asr_pool.shutdown(wait=True, cancel_futures=True)
        if hasattr(self, "_brain_pool"):
            self._brain_pool.shutdown(wait=True, cancel_futures=True)
        if self.brain.done() and not self.brain.exception():
            try:
                self.brain.result().close()
            except Exception:  # noqa: BLE001
                pass
