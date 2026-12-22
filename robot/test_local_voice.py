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

    def test_next_phrase_is_rendered_after_first_starts(self):
        v = self.voice
        text = "今天天气挺好的，我们一起出去走走怎么样？"
        events = []
        def render(part, **params):
            events.append((part, params["tone"]))
            return np.ones(500), 24000
        v._cosy_tts.render.side_effect = render
        v.sd.play.side_effect = lambda *args: events.append("play")
        v._speak_cosyvoice(text, {"tone": "happy"}, None, 0)
        self.assertEqual(events, [("今天天气挺好的，", "happy"), "play",
                                  ("我们一起出去走走怎么样？", "happy"), "play"])

    def test_interrupt_after_first_phrase(self):
        v = self.voice
        v._cosy_tts.render.return_value = np.ones(500), 24000
        def interrupt(*args):
            v._tts_token += 1
        v.sd.play.side_effect = interrupt
        v._speak_cosyvoice("今天天气挺好的，我们一起出去走走怎么样？", {}, None, 0)
        v._cosy_tts.render.assert_called_once()
        v.sd.play.assert_called_once()

    def test_cache_separates_tones_and_reapplies_energy(self):
        from collections import OrderedDict
        from voice.tts_mac import TTS
        tts = TTS.__new__(TTS)
        tts._short_audio = OrderedDict()
        tts._mps_cache = None
        tts._timbre = "custom"
        tts.model = Mock(sample_rate=24000)
        audio = Mock()
        audio.squeeze.return_value.cpu.return_value.numpy.return_value = np.array([.2, -.2])
        tts._inference = Mock(return_value=[{"tts_speech": audio}])
        normal, _ = tts.render("在呢。")
        quiet, _ = tts.render("在呢。", energy=.8)
        np.testing.assert_allclose(quiet, normal * .8)
        tts._inference.assert_called_once()
        tts.render("在呢。", tone="happy")
        self.assertEqual(tts._inference.call_count, 2)
