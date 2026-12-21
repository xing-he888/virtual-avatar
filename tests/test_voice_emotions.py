import unittest
from unittest.mock import Mock, patch

from voice import tone, tts_mac
from tools.check_voice_emotions import CASES, PAD


class VoiceTest(unittest.TestCase):
    @patch.object(tts_mac, "_PROMPT_IS_USER", True)
    def test_switch_and_restore(self):
        v = tts_mac.TTS.__new__(tts_mac.TTS)
        v.model = Mock()
        v._synth = Mock()
        fe = v.model.frontend
        fe.spk2info = {"default": {"embedding": "A"}}
        fe._extract_text_token.side_effect = lambda s: (s, len(s))
        v.use_default()
        fe.spk2info["custom"] = {"embedding": "B"}
        v.use_reference("text", "file")
        for ref in ("B", "A"):
            if ref == "A":
                v.use_default()
            for name, values in CASES.items():
                self.assertEqual(tone.pick_tone(PAD(*values)), name)
                v._inference("你好", name, 1.2)
                method = v.model.inference_zero_shot
                v.model.inference_instruct2.assert_not_called()
                args = method.call_args.kwargs
                self.assertEqual(args["speed"], 1)
                slot = fe.spk2info[args["zero_shot_spk_id"]]
                self.assertEqual(slot["embedding"], ref)
                if name != "neutral":
                    ref_text = "text" if ref == "B" else tts_mac.PROMPT_TEXT.split("<|endofprompt|>")[-1]
                    self.assertEqual(slot["prompt_text"], tone.instruct(name) + ref_text)
