import unittest
from unittest.mock import Mock

from speech_context import correct_transcript, conversational_question
from speech_control import Voice
from test_integration import make_conv
from wake import WakeSession


class SpeechContextTests(unittest.TestCase):
    def test_two_sources_required(self):
        text = "平原胡校区的图书管几点开门？"
        turns = ["你：平原湖校区\n小星：我们刚聊过图书馆。"]
        self.assertEqual(correct_transcript(text, turns), "平原湖校区的图书馆几点开门？")
        self.assertEqual(correct_transcript(text, []), text)
        self.assertEqual(correct_transcript(text, turns + ["无关"]*3), text)
        self.assertEqual(correct_transcript("卡啡", ["咖啡"]), "卡啡")
        self.assertEqual(correct_transcript("想喝卡啡", ["咖啡和卡啡"]), "想喝卡啡")

    def test_protected_inputs(self):
        for text in ("我叫卡啡，爱喝茶", "不要喝卡啡", "‘卡啡’怎么写，喝的那个",
                     "往前走无弥", "左转去图书管借书", "停", "我想喝5杯奶茶"):
            self.assertEqual(correct_transcript(text, ["咖啡、图书馆、五米"]), text)

    def test_correction_before_dispatch(self):
        v = Voice.__new__(Voice)
        v._wake = WakeSession(mode="direct")
        v._brain_future = v.motion = None
        v._stop_speaker = Mock()
        v._conv = Mock(return_value=Mock(turns=["你：今天喝咖啡。"]))
        v._dispatch_turn = Mock()
        v._handle_decoded_text("我想喝卡啡。", manual=False, now=10, meta={"end_t": 10})
        v._dispatch_turn.assert_called_once_with("我想喝咖啡。", 10)

    def test_call_budget_and_ambiguity(self):
        for text, count in [("你觉得我适合养猫吗？", 1), ("你能听见我说话吗？", 0),
                            ("往前走无弥", 0)]:
            conv, calls = make_conv('{"reply":"我们聊聊吧。","steps":[]}')
            self.addCleanup(conv.close)
            st = conv.begin_turn(text)
            res = conv.run_turn(text, resume=st)
            self.assertFalse(res.error)
            self.assertEqual(res.steps, ())
            self.assertTrue(res.reply)
            self.assertEqual(len(calls), count)
            if "无弥" in text:
                self.assertIn("多少米", res.reply)
        self.assertFalse(conversational_question("你还记得我昨天推荐的书吗？"))
