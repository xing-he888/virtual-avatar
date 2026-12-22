import os
import threading
import unittest
from collections import deque
from unittest.mock import Mock, patch

import numpy as np

from hearing import SpeechGate, frames, load_asr
from speech_control import Brain, Voice


class HearingTests(unittest.TestCase):
    def test_frame_size(self):
        for rate in (16000, 44100, 48000):
            block = np.zeros(int(rate * .032), dtype=np.float32)
            self.assertEqual(next(frames([block], rate)).shape, (512,))

    @patch.dict(os.environ, {"WALLE_VAD": "energy"})
    def test_gate_hysteresis_and_echo(self):
        gate = SpeechGate()
        frame = np.tile(np.array([.007, -.007], dtype=np.float32), 256)
        gate.model = Mock()
        gate.tensor = lambda x: x
        gate.model.return_value.item.return_value = .39
        self.assertFalse(gate.active(frame, False, False))
        self.assertTrue(gate.active(frame, False, True))
        self.assertFalse(gate.active(frame, True, True))
        gate.reset()
        gate.model.reset_states.assert_called_once()

    @patch.dict(os.environ, {"WALLE_ASR": "auto"}, clear=True)
    @patch("hearing.SenseVoice", side_effect=FileNotFoundError)
    def test_missing_model_falls_back(self, _):
        with patch.dict("sys.modules", {"whisper": Mock()}):
            self.assertEqual(load_asr()[0], "base")

    def test_sensevoice_stop(self):
        brain = Brain.__new__(Brain)
        brain._asr_lock = threading.Lock()
        brain.asr_model_name = "sensevoice"
        brain.asr = Mock()
        brain.asr.transcribe.return_value = {"text": "停。"}
        self.assertEqual(brain.decode_with_meta(np.tile([-.1, .1], 3000)), ("停", "stop"))

    def test_buffered_frames_use_audio_time(self):
        v = Voice.__new__(Voice)
        v._bg_lock = threading.Lock()
        v._bg_stream = True
        v.stream = v.motion = None
        v._bg_rate = 48000
        v._preroll = deque(maxlen=8)
        v._utt_chunks = []
        v._reset_utt()
        v.is_speaking = lambda: False
        v._submit_audio = Mock()
        v._gate = Mock()
        v._gate.active.side_effect = [False]*9 + [True]*3 + [False]*30
        v._bg_buf = deque([np.zeros(1536, dtype=np.float32)]*42)
        v._drain_bg_vad(100.)
        v._submit_audio.assert_called_once()
        audio, rate = v._submit_audio.call_args.args
        self.assertEqual(rate, 16000)
        self.assertEqual(len(audio), (8 + 3 + 16)*512)
