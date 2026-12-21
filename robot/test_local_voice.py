import os
import unittest
from unittest.mock import Mock, patch
import numpy as np
from speech_control import Voice


class LocalVoiceTest(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ), patch("speech_control.Brain"):
            os.environ.pop("WALLE_TTS", None)
            v = self.voice = Voice(initial_mode="off")
        self.addCleanup(v._asr_pool.shutdown)
        self.addCleanup(v._brain_pool.shutdown)
        v.sd = Mock()
        v.sd.get_stream.return_value = None
        v._cosy_tts = Mock()

    def test_default_prosody(self):
        v = self.voice
        self.assertTrue(v._use_cosyvoice)
        v._cosy_tts.render.return_value = np.ones(500), 24000
        params = dict(rate=1.14, pitch=1.136, energy=1.12, tone="happy")
        v._speak_cosyvoice("你好", params, None, 0)
        v._cosy_tts.render.assert_called_once_with("你好", **params)
        v.sd.play.assert_called_once()

    @patch("speech_control.subprocess")
    def test_cancel_during_render(self, proc):
        v = self.voice
        def cancel(*args, **kwargs):
            v._stop_speaker()
            return np.ones(500), 24000
        v._cosy_tts.render.side_effect = cancel
        v._speak_cosyvoice("你好", {}, None, 0)
        v.sd.play.assert_not_called()
        proc.Popen.assert_not_called()

    @patch("speech_control.subprocess")
    def test_fallback(self, proc):
        v = self.voice
        v._cosy_tts.render.side_effect = RuntimeError("test")
        v._speak_cosyvoice("你好", {}, None, 0)
        self.assertEqual(proc.Popen.call_args.args[0][:3], ["say", "-v", "Tingting"])
