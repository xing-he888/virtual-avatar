"""Unit tests for robot/wake.py (wake words, stop, echo suppression, active window)."""
import unittest

from wake import (
    ACTIVE,
    OFF,
    SLEEP,
    WakeSession,
    is_control_intent,
    is_echo,
    is_emergency_stop,
    is_noise_transcript,
    parse_wake,
)


class WakeParseTests(unittest.TestCase):
    def test_bare_wake_words(self):
        for text in ("小星", "小星！", "嗨，小星", "你好瓦力", "瓦力", "小星你好", "小星在吗"):
            with self.subTest(text=text):
                self.assertEqual(parse_wake(text), (True, ""))

    def test_chained_wake_and_command(self):
        self.assertEqual(parse_wake("小星，往前走半米"), (True, "往前走半米"))
        self.assertEqual(parse_wake("你好，瓦力，左转九十度。"), (True, "左转九十度"))
        self.assertEqual(parse_wake("往前走半米，小星"), (True, "往前走半米"))
        self.assertEqual(parse_wake("小新，今天开心吗"), (True, "今天开心吗"))
        self.assertEqual(parse_wake("小星向前走"), (True, "向前走"))
        self.assertEqual(parse_wake("瓦力左转"), (True, "左转"))

    def test_non_wake_and_careful_not_woken(self):
        for text in ("今天天气不错", "小心点", "小心前面有台阶", "我们去看星星", "星星眼真好看"):
            with self.subTest(text=text):
                self.assertEqual(parse_wake(text), (False, ""))


class StopAndControlTests(unittest.TestCase):
    def test_emergency_stop_positive(self):
        for text in (
            "停", "停下", "停止", "别动", "急停", "刹车", "小星，停下", "瓦力别动", "马上停！",
            "停停停", "停，停，停！", "停下停下停下", "停，小星",
            "好停" + "停" * 60, "好，停", "好的，停下",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_emergency_stop(text))
                self.assertFalse(is_noise_transcript(text))

    def test_emergency_stop_negative(self):
        for text in ("别停", "不要停", "不停", "停了吗？", "为什么停", "如果停下来", "他说停", "他说停停停"):
            with self.subTest(text=text):
                self.assertFalse(is_emergency_stop(text))

    def test_control_intent(self):
        for text in ("左转", "往前走半米", "往前走半米好吗？", "我叫小明左转", "停下", "掉头"):
            with self.subTest(text=text):
                self.assertTrue(is_control_intent(text))
        for text in ("你好", "今天天气真好", "我叫王小明"):
            with self.subTest(text=text):
                self.assertFalse(is_control_intent(text))


class EchoAndNoiseTests(unittest.TestCase):
    def test_echo_suppresses_self_speech(self):
        spoken = "好的，我先向左转九十度，然后往前走半米。"
        self.assertTrue(is_echo("我先向左转九十度", spoken, speaking=True))
        self.assertTrue(is_echo("好的我先向左转", spoken, speaking=False, since_end=0.5))
        self.assertFalse(is_echo("我先向左转九十度", spoken, speaking=False, since_end=3.0))
        # Partial action echo caught inside 2.0s tail window; opposite direction still allowed.
        self.assertTrue(is_echo("先走两米吧", "好，那我往前走两米。", speaking=False, since_end=1.6))
        self.assertFalse(is_echo("往后退两米", "好，那我往前走两米。", speaking=False, since_end=1.6))

    def test_echo_never_blocks_stop_or_new_wake_command(self):
        spoken = "好的，我停下来准备重新出发。"
        self.assertFalse(is_echo("停下", spoken, speaking=True))
        self.assertFalse(is_echo("小星，往后退一米", spoken, speaking=True))

    def test_noise_filter(self):
        self.assertTrue(is_noise_transcript(""))
        self.assertTrue(is_noise_transcript("谢谢观看。"))
        self.assertTrue(is_noise_transcript("哈哈哈哈哈哈"))
        self.assertTrue(is_noise_transcript("低音量幻觉", no_speech_prob=0.9, avg_logprob=-1.2))
        self.assertTrue(is_noise_transcript("高压缩比复读", compression_ratio=2.8))
        self.assertTrue(is_noise_transcript("前缀加上刺刺刺刺刺刺刺刺刺刺"))
        self.assertFalse(is_noise_transcript("好好好，往前走"))
        self.assertFalse(is_noise_transcript("小星，往前走半米", no_speech_prob=0.05, avg_logprob=-0.2))


class WakeSessionTests(unittest.TestCase):
    def test_sleep_active_lifecycle(self):
        s = WakeSession(mode="wake", active_window_s=15.0)
        self.assertEqual(s.state(0.0), SLEEP)
        # Unaddressed speech ignored in SLEEP
        self.assertEqual(s.route_text("今天吃什么", 1.0).kind, "ignore")
        # Bare wake enters ACTIVE and returns wake_ack
        ev = s.route_text("小星", 2.0)
        self.assertEqual(ev.kind, "wake_ack")
        self.assertEqual(s.state(3.0), ACTIVE)
        # Follow-up accepted without wake word within 15s
        ev2 = s.route_text("往前走半米", 10.0)
        self.assertEqual((ev2.kind, ev2.text), ("turn", "往前走半米"))
        # Window does not expire while busy
        ev3 = s.route_text("再来一次", 30.0, busy=True)
        self.assertEqual(ev3.kind, "turn")
        # After 15s idle, returns to SLEEP
        self.assertEqual(s.state(46.0), SLEEP)
        self.assertEqual(s.route_text("随便聊聊", 47.0).kind, "ignore")
        # Chained wake + command goes straight to turn
        ev4 = s.route_text("瓦力，向右转九十度", 48.0)
        self.assertEqual((ev4.kind, ev4.text, ev4.woken), ("turn", "向右转九十度", True))

    def test_stop_and_mode_cycle(self):
        s = WakeSession(mode="wake")
        self.assertEqual(s.route_text("停下", 0.0).kind, "stop")
        self.assertEqual(s.route_text("停停停", 0.0, speaking=True, last_spoken="好的").kind, "stop")
        self.assertEqual(s.route_text("停，停，停！", 0.0, speaking=True, last_spoken="好的").kind, "stop")
        self.assertEqual(s.route_text("停，小星", 0.0).kind, "stop")
        self.assertEqual(s.cycle_mode(), "direct")
        self.assertEqual(s.state(0.0), ACTIVE)
        self.assertEqual(s.route_text("不用唤醒也能说", 1.0).kind, "turn")
        self.assertEqual(s.cycle_mode(), "off")
        self.assertEqual(s.state(0.0), OFF)
        self.assertEqual(s.route_text("小星，前进", 2.0).kind, "ignore")
        self.assertEqual(s.route_text("小星，前进", 2.0, manual=True).kind, "turn")
        self.assertEqual(s.cycle_mode(), "wake")


if __name__ == "__main__":
    unittest.main()
