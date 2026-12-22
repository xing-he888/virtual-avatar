import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from reply_stream import consume, partial_phrase
from speech_control import speech_phrases
from test_integration import make_conv
from dialogue import Conversation


def event(text, reason=None):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text),
                                                    finish_reason=reason)])


class Stream:
    def __init__(self, items):
        self.items = items
        self.closed = False

    def __iter__(self):
        return iter(self.items)

    def close(self):
        self.closed = True


class StreamTests(unittest.TestCase):
    def test_escapes_and_partial_json(self):
        text = '可以试试“晴天”这首歌。然后再听另一首。'
        raw = json.dumps({"reply": text, "steps": []})
        self.assertEqual(partial_phrase(raw[:raw.index('\\u3002') + 4]), "")
        self.assertEqual(partial_phrase(raw), speech_phrases(text)[0])
        self.assertEqual(partial_phrase('{"reply":"你说\\"好\\"，我就放心了。'), '你说"好"，')
        self.assertEqual(partial_phrase('{"steps":[],"reply":"在呢。"}'), "")
        self.assertEqual(partial_phrase('{"reply":"你好。"'), "你好。")

    def test_preview_precedes_finish(self):
        preview = Mock()
        def events():
            yield event(None)
            yield event('{"reply":"我们一起去看')
            preview.assert_not_called()
            yield event('书吧。')
            preview.assert_called_once_with("我们一起去看书吧。")
            yield event('你想看什么？","steps":[]}')
            yield event(None, "stop")
            yield SimpleNamespace(choices=[])
        stream = Stream(events())
        result = consume(stream, preview, lambda: True, 15)
        self.assertTrue(stream.closed)
        self.assertEqual(json.loads(result)["reply"], "我们一起去看书吧。你想看什么？")
        preview.assert_called_once()

    def test_interruption_and_truncation(self):
        for active, cause in [(False, InterruptedError), (True, ValueError)]:
            stream = Stream([event('{"reply":"还没', "length")])
            preview = Mock()
            with self.assertRaises(cause):
                consume(stream, preview, lambda: active, 15)
            self.assertTrue(stream.closed)
            preview.assert_not_called()

    def test_invalid_action_never_published_after_preview(self):
        c, _ = make_conv()
        self.addCleanup(c.close)
        c.chat = Conversation.chat.__get__(c)
        c.llm.chat_raw = Mock(return_value=Stream([
            event('{"reply":"好的，我准备左转。'), event('","steps":[["left",500]]}', "stop")]))
        state = c.begin_turn("左转")
        preview = state["voice_preview"] = Mock()
        result = c.run_turn("左转", resume=state)
        preview.assert_called_once()
        self.assertIn("tone", preview.call_args.args[1])
        self.assertTrue(result.error)
        self.assertEqual((result.reply, result.steps), ("", ()))

    def test_one_emotion_snapshot_and_successful_validation(self):
        c, _ = make_conv()
        self.addCleanup(c.close)
        c.chat = Conversation.chat.__get__(c)
        c.llm.chat_raw = Mock(return_value=Stream([
            event('{"reply":"我在这里陪你。'), event('聊聊吧。","steps":[]}', "stop")]))
        state = c.begin_turn("你能陪我聊天吗")
        preview = state["voice_preview"] = Mock()
        c.current_prosody = Mock(return_value=dict(tone="soft", energy=.92))
        result = c.run_turn("你能陪我聊天吗", resume=state)
        self.assertFalse(result.error)
        preview.assert_called_once_with("我在这里陪你。", result.prosody, result.epoch)
        self.assertEqual(result.prosody["tone"], "soft")
        self.assertEqual(result.reply, "我在这里陪你。聊聊吧。")
        self.assertEqual(result.steps, ())
        self.assertTrue(c.llm.chat_raw.call_args.kwargs["stream"])
