"""Offline integration tests for robot/dialogue.py + dh.brain embodied adapter."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

ROBOT_DIR = Path(__file__).resolve().parent
ROOT = ROBOT_DIR.parent
for p in (str(ROOT), str(ROBOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dh.limbic.emotion import PAD  # noqa: E402
from dh.memory.embed import hash_embed  # noqa: E402
from dh import DigitalHuman, MemoryStore  # noqa: E402
from dialogue import Conversation, create_mind  # noqa: E402
from speech_control import compute_say_rate  # noqa: E402


def make_conv(reply_json: str | None = None, *, raise_exc: Exception | None = None, configured: bool = True):
    mind = DigitalHuman(store=MemoryStore(":memory:"), embed_fn=hash_embed, seed=7)
    conv = Conversation(mind, settings_path="/nonexistent/settings.json", enable_late_extract=False, owns_store=True)
    conv.llm.configured = Mock(return_value=configured)
    calls = []

    def fake_chat(system_prompt, user_text, timeout=15, temperature=0.1):
        calls.append((system_prompt, user_text))
        if raise_exc is not None:
            raise raise_exc
        return reply_json

    conv.chat = fake_chat
    return conv, calls


class DialogueBrainIntegrationTests(unittest.TestCase):
    def test_single_llm_call_and_clean_memory_writeback(self):
        payload = json.dumps({"reply": "好呀，我向左转九十度。", "steps": [["left", 90]]}, ensure_ascii=False)
        conv, calls = make_conv(payload)
        try:
            res = conv.run_turn("向左转九十度", previous=("forward", 0.5))
            self.assertEqual(len(calls), 1)  # Single foreground LLM call (no double appraisal)
            self.assertEqual(res.reply, "好呀，我向左转九十度。")
            self.assertEqual(res.steps, (("left", 90.0),))
            self.assertIn("rate", res.prosody)
            self.assertIn("tone", res.prosody)
            self.assertIn("forward", calls[0][1])
            # Clean Chinese text (NOT raw JSON) must be persisted in obs
            rows = [
                r["payload"]
                for r in conv.mind.store.con.execute("SELECT payload FROM obs WHERE source='小星'")
            ]
            self.assertIn("好呀，我向左转九十度。", rows)
            self.assertFalse(any('"steps"' in row for row in rows))
        finally:
            conv.close()

    def test_defer_does_not_swallow_control_command(self):
        payload = json.dumps({"reply": "行，我左转。", "steps": [["left", 90]]}, ensure_ascii=False)
        conv, calls = make_conv(payload)
        try:
            conv.mind.affect.state = PAD(0.0, -0.95, 0.0)  # sleepy defer mood
            res = conv.run_turn("左转")
            self.assertFalse(res.deferred)
            self.assertEqual(res.route, "llm")
            self.assertEqual(res.steps, (("left", 90.0),))
            self.assertEqual(len(calls), 1)
        finally:
            conv.close()

    def test_compound_intro_with_control_does_not_pollute_owner(self):
        payload = json.dumps({"reply": "你好小明，我先左转。", "steps": [["left", 90]]}, ensure_ascii=False)
        conv, _ = make_conv(payload)
        try:
            res = conv.run_turn("我叫小明左转")
            self.assertIsNone(conv.mind.store.get_owner())
            self.assertEqual(res.steps, (("left", 90.0),))
            # Pure self-intro still registers owner via native ack path
            res_ack = conv.run_turn("我叫小明")
            self.assertEqual(res_ack.route, "ack")
            self.assertEqual(res_ack.steps, ())
            self.assertEqual(conv.mind.store.get_owner(), "小明")
        finally:
            conv.close()

    def test_fast_hit_and_offline_paths_emit_no_motion(self):
        conv, calls = make_conv(json.dumps({"reply": "不会调我", "steps": [["forward", 1]]}))
        try:
            conv.mind.hear("老王的电话是 13800001234", speaker="张姨", t=10.0)
            res = conv.run_turn("老王现在电话是多少")
            self.assertEqual(res.route, "fast")
            self.assertEqual(res.leg, "fast_hit")
            self.assertIn("13800001234", res.reply)
            self.assertEqual(res.steps, ())
            self.assertEqual(len(calls), 0)
        finally:
            conv.close()

        conv_off, calls_off = make_conv(None, configured=False)
        try:
            res_off = conv_off.run_turn("你好")
            self.assertEqual(res_off.route, "offline")
            self.assertEqual(res_off.steps, ())
            self.assertTrue(res_off.reply)
            self.assertEqual(len(calls_off), 0)
        finally:
            conv_off.close()

    def test_invalid_json_fails_closed_without_offline_fallback(self):
        conv, _ = make_conv('{"reply":"越界","steps":[["forward",9]]}')
        try:
            res = conv.run_turn("往前走九米")
            self.assertTrue(res.error)
            self.assertEqual(res.reply, "")
            self.assertEqual(res.steps, ())
            with self.assertRaises(ValueError):
                conv.respond("往前走九米")
        finally:
            conv.close()

    def test_epoch_interrupt_drops_stale_reply_but_keeps_user_obs(self):
        payload = json.dumps({"reply": "旧回答", "steps": [["forward", 1]]}, ensure_ascii=False)
        conv, _ = make_conv(payload)
        try:
            st = conv.begin_turn("往前走一米")
            conv.bump_epoch()  # simulate user barge-in / Space while thinking
            res = conv.run_turn("往前走一米", resume=st)
            self.assertTrue(res.dropped)
            self.assertEqual(res.reply, "")
            self.assertEqual(res.steps, ())
            user_rows = [
                r["payload"]
                for r in conv.mind.store.con.execute("SELECT payload FROM obs WHERE source='用户'")
            ]
            self.assertIn("往前走一米", user_rows)
        finally:
            conv.close()

    def test_persistent_isolated_store_survives_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "walle_sim" / "walle_sim.db"
            m1 = create_mind(db_path=db_path)
            c1 = Conversation(m1, settings_path="/nonexistent/settings.json", enable_late_extract=False, owns_store=True)
            c1.mind.hear("老王的电话是 13911112222", speaker="用户")
            c1.mind.affect.state = PAD(0.6, 0.3, 0.2)
            c1.close()

            m2 = create_mind(db_path=db_path)
            c2 = Conversation(m2, settings_path="/nonexistent/settings.json", enable_late_extract=False, owns_store=True)
            c2.llm.configured = Mock(return_value=False)
            try:
                res = c2.run_turn("老王现在电话是多少")
                self.assertIn("13911112222", res.reply)
                self.assertGreater(c2.mind.affect.state.p, 0.3)
            finally:
                c2.close()

    def test_compute_say_rate_reflects_prosody(self):
        self.assertGreater(
            compute_say_rate({"rate": 1.3, "tone": "happy"}),
            compute_say_rate({"rate": 0.8, "tone": "sad"}),
        )

    def test_valence_gun_context_and_uncertain_asr_blocked(self):
        from dh.extract.rules import Extractor
        import time
        from collections import deque
        from concurrent.futures import Future
        from speech_control import Voice
        from wake import WakeSession

        # Real insults stay negative; garbled/normal compound words stay neutral.
        self.assertLess(Extractor.valence("滚"), 0)
        self.assertLess(Extractor.valence("你滚"), 0)
        self.assertLess(Extractor.valence("给我滚"), 0)
        self.assertLess(Extractor.valence("滚开"), 0)
        self.assertEqual(Extractor.valence("看我运气只会有点光泽滚。"), 0)
        self.assertEqual(Extractor.valence("轮子在滚动"), 0)

        # Low-confidence uncertain ASR must not reach brain or affect mood.
        v = Voice.__new__(Voice)
        v.brain = Future()
        v.brain.set_result(Mock())
        v.stream = None
        v.status = "DIRECT listening"
        v.motion = None
        v.speaker = None
        v.playing = False
        v.handsfree = True
        v.demo = []
        v.pending = None
        v.expires = 0.0
        v._wake = WakeSession(mode="direct")
        v._capture_gen = 0
        v._brain_future = None
        v._stop_requested = False
        v._bg_stream = None
        v._last_spoken = ""
        v._spoke_end_t = 0.0
        v._dispatch_turn = Mock()
        f_unc = Future()
        f_unc.set_result(("看我运气只会有点光泽滚", "uncertain"))
        v._asr_queue = deque([(f_unc, 0, False, time.monotonic() + 10.0, {})])
        v.poll()
        v._dispatch_turn.assert_not_called()

    def test_asr_queue_preserves_stop_and_returns_stop_immediately(self):
        import threading
        import time
        from collections import deque
        from concurrent.futures import Future
        from motion import Motion
        from speech_control import Voice
        from wake import WakeSession

        v = Voice.__new__(Voice)
        v.brain = Future()
        v.brain.set_result(Mock())
        v.stream = None
        v.status = "WAKE: ACTIVE"
        v.motion = Motion([("forward", 1.0)])
        v.speaker = None
        v.playing = False
        v.handsfree = True
        v.demo = []
        v.pending = None
        v.expires = 0.0
        v._wake = WakeSession(mode="wake")
        v._wake.activate(time.monotonic())
        v._capture_gen = 0
        v._asr_queue = deque()
        v._brain_future = None
        v._brain_pool = Mock()
        v._stop_requested = False
        v._bg_stream = None
        v._bg_buf = deque(["stale_chunk"])
        v._bg_lock = threading.Lock()
        v._preroll = deque(["pre_chunk"])
        v._last_spoken = "好的，我往前走。"
        v._spoke_end_t = 0.0
        v.speak = Mock()

        f_stop = Future()
        f_stop.set_result("停停停")
        f_noise = Future()
        f_noise.set_result("今天天气不错")
        v._asr_queue.append((f_stop, 0, False, time.monotonic() + 10.0, {}))
        v._asr_queue.append((f_noise, 0, False, time.monotonic() + 10.0, {}))

        # Must immediately return "stop" on the very same poll frame, clear motion, and flush audio buffers
        self.assertEqual(v.poll(), "stop")
        self.assertIsNone(v.motion)
        self.assertEqual(len(v._bg_buf), 0)
        self.assertEqual(len(v._preroll), 0)
        self.assertEqual(len(v._asr_queue), 0)

    def test_capture_time_echo_blocks_slow_asr_self_trigger(self):
        import time
        from collections import deque
        from concurrent.futures import Future
        from speech_control import Voice
        from wake import WakeSession

        v = Voice.__new__(Voice)
        v.brain = Future()
        v.brain.set_result(Mock())
        v.stream = None
        v.status = "DIRECT listening"
        v.motion = None
        v.speaker = None
        v.playing = False
        v.handsfree = True
        v.demo = []
        v.pending = None
        v.expires = 0.0
        v._wake = WakeSession(mode="direct")
        v._capture_gen = 0
        v._brain_future = None
        v._stop_requested = False
        v._bg_stream = None
        v._last_spoken = "好的，我先向左转九十度。"
        # Speaker finished 5 seconds ago at ASR completion time,
        # but the audio segment overlapped playback when captured.
        v._spoke_end_t = time.monotonic() - 5.0
        v._dispatch_turn = Mock()

        f_echo = Future()
        f_echo.set_result("我先向左转九十度")
        v._asr_queue = deque([(
            f_echo,
            0,
            False,
            time.monotonic() + 10.0,
            {
                "spoken": "好的，我先向左转九十度。",
                "overlapped": True,
                "end_t": time.monotonic() - 4.0,
                "last_spoke_end_t": time.monotonic() - 5.0,
            },
        )])

        v.poll()
        v._dispatch_turn.assert_not_called()

    def test_bg_stream_start_failure_stays_none_for_retry(self):
        import threading
        from collections import deque
        from speech_control import Voice
        from wake import WakeSession

        v = Voice.__new__(Voice)
        v._bg_stream = None
        v.stream = None
        v._wake = WakeSession(mode="wake")
        v.handsfree = True
        v._bg_retry_at = 0.0
        v._bg_buf = deque()
        v._bg_lock = threading.Lock()
        bad_stream = Mock()
        bad_stream.start.side_effect = RuntimeError("device busy")
        v.sd = Mock()
        v.sd.query_devices.side_effect = [
            [{"name": "MacBook Mic", "max_input_channels": 1}],
            {"name": "MacBook Mic", "default_samplerate": 48000},
        ]
        v.sd.InputStream.return_value = bad_stream

        v._ensure_bg_stream()
        self.assertIsNone(v._bg_stream)
        bad_stream.close.assert_called_once()
        self.assertGreater(v._bg_retry_at, 0.0)

    def test_startup_greeting_once_and_respects_history(self):
        import time
        conv, _ = make_conv(None, configured=False)
        try:
            g1 = conv.build_startup_greeting()
            self.assertIsNotNone(g1)
            self.assertIn("醒", g1[0])
            self.assertIn("tone", g1[1])
            self.assertIsNone(conv.build_startup_greeting())
        finally:
            conv.close()

        conv2, _ = make_conv(None, configured=False)
        try:
            now = time.time()
            conv2.mind.store.add_obs(now - 7200, "told", "text", "你好", source="用户", rel=1, seg_bnd=0.0)
            g2 = conv2.build_startup_greeting(now=now)
            self.assertIsNotNone(g2)
            self.assertIn("好久没见", g2[0])
        finally:
            conv2.close()

    def test_wander_note_cooldown_and_proactive_compose(self):
        import time
        conv, calls = make_conv("说起来，我突然想起你上次说喜欢江边。")
        try:
            conv.quiet_hours = None
            conv.proactive_cooldown_s = 180.0
            conv._last_proactive_t = 0.0
            now = time.time()
            self.assertTrue(conv._enqueue_proactive("wander", "江边的汽笛", now=now))
            item = conv.pop_proactive()
            self.assertEqual(item["content"], "江边的汽笛")
            conv.last_wander = {"t": now, "thoughts": ["江边的汽笛"]}
            ctx = conv._build_embodied_context(conv.mind, {"text": "你好", "ctx": None})
            self.assertIn("江边的汽笛", ctx)

            ep = conv.epoch_now()
            out = conv.compose_proactive(item["content"], epoch=ep)
            self.assertIsNotNone(out)
            self.assertIn("江边", out[0])
            self.assertEqual(len(calls), 1)

            # Cooldown prevents spam right after speaking
            self.assertFalse(conv._enqueue_proactive("wander", "另一件事", now=time.time()))

            # Stale epoch drops proactive utterance cleanly
            stale_ep = conv.epoch_now()
            conv.bump_epoch()
            self.assertIsNone(conv.compose_proactive("旧想法", epoch=stale_ep))
        finally:
            conv.close()


if __name__ == "__main__":
    unittest.main()
