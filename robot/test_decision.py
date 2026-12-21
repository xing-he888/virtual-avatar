"""Independent tests for decision.validate / decision.decide (chat is always mocked)."""
import json
import unittest
from unittest.mock import Mock

try:
    from decision import decide, validate
except ImportError:  # pragma: no cover - package-style layout
    from .decision import decide, validate


def plan(steps=None, reply="好的"):
    return json.dumps({"reply": reply, "steps": [] if steps is None else steps})


def settings(call):
    args, kw = call
    return (kw.get("timeout", args[2] if len(args) > 2 else None),
            kw.get("temperature", args[3] if len(args) > 3 else None))


class ValidateTests(unittest.TestCase):
    def test_valid_single_action(self):
        reply, steps = validate(plan([["left", 90]]))
        self.assertEqual(reply, "好的")
        self.assertEqual(steps, [("left", 90)])

    def test_valid_empty_plan(self):
        self.assertEqual(validate(plan()), ("好的", []))

    def test_valid_four_actions_and_float(self):
        _, steps = validate(plan([["forward", 1.5], ["back", 0.25],
                                  ["left", 45.0], ["right", 360]]))
        self.assertEqual(len(steps), 4)
        self.assertEqual(steps[0][0], "forward")

    def test_valid_stop_alone(self):
        self.assertEqual(validate(plan([["stop", 0]]))[1], [("stop", 0)])

    def test_rejects_too_many_steps(self):
        with self.assertRaises(ValueError):
            validate(plan([["left", 1]] * 7))

    def test_accepts_full_control_vocabulary(self):
        _, steps = validate(plan([
            ["forward", 10, 2], ["adjust_speed", 0.5], ["pan", -30],
            ["look_around", 1], ["spawn", "lib"], ["speed", 1.5],
        ]))
        self.assertEqual(steps, [
            ("forward", 10.0, 2.0), ("adjust_speed", 0.5), ("pan", -30.0),
            ("look_around", 1.0), ("spawn", "lib"), ("speed", 1.5),
        ])
        for extra in ([["reset", 0]], [["status", 0]], [["resume", 0]], [["listen", "wake"]]):
            with self.subTest(extra=extra):
                validate(plan(extra))

    def test_rejects_bad_controls(self):
        for steps in ([["forward", 1, 5]], [["forward", 1, 0]], [["pan", 90]],
                      [["pan", -60]], [["env", "night"]], [["view", "bird"]],
                      [["labels", 0]], [["rotate", 1]], [["follow", 1]],
                      [["spawn", "mars"]], [["speed", 9]], [["listen", "loud"]]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate(plan(steps))

    def test_rejects_unknown_action(self):
        with self.assertRaises(ValueError):
            validate(plan([["jump", 1]]))

    def test_rejects_out_of_range(self):
        for steps in ([["forward", 0]], [["left", 0]],
                      [["left", 361]], [["back", -1]]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate(plan(steps))

    def test_accepts_arbitrary_positive_distance(self):
        for dist in (3, 10, 50.5, 500):
            with self.subTest(dist=dist):
                _, steps = validate(plan([["forward", dist]]))
                self.assertEqual(steps, [("forward", float(dist))])

    def test_rejects_bad_stop(self):
        for steps in ([["stop", 0], ["left", 1]], [["stop", 5]]):
            with self.subTest(steps=steps), self.assertRaises(ValueError):
                validate(plan(steps))

    def test_rejects_bool_and_non_finite(self):
        bad = (plan([["left", True]]),
               '{"reply":"x","steps":[["left",NaN]]}',
               '{"reply":"x","steps":[["left",Infinity]]}')
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate(raw)

    def test_rejects_malformed(self):
        for raw in ("not json", "[]", '{"reply":1,"steps":[]}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate(raw)


class DecideTests(unittest.TestCase):
    def test_decide_single_chat_call_and_result(self):
        chat = Mock(return_value=plan([["left", 90]]))
        reply, steps = decide(chat, "往左转九十度", "开心", None)
        self.assertEqual(chat.call_count, 1)
        t, temp = settings(chat.call_args)
        self.assertTrue(t is None or t == 15)
        self.assertTrue(temp is None or temp == 0.1)
        self.assertEqual((reply, steps), ("好的", [("left", 90)]))

    def test_decide_uses_text_and_context(self):
        chat = Mock(return_value=plan())
        decide(chat, "停", "有点累", ("stop", 0))
        args, kw = chat.call_args
        prompt = args[0] if args else kw["system_prompt"]
        text = args[1] if len(args) > 1 else kw["user_text"]
        self.assertIsInstance(prompt, str)
        self.assertIn("停", text)

    def test_decide_invalid_plan_raises(self):
        with self.assertRaises(ValueError):
            decide(Mock(return_value=plan([["jump", 9]])), "跳", "", None)

    def test_decide_previous_optional(self):
        reply, steps = decide(Mock(return_value=plan()), "你好", "")
        self.assertIsInstance(reply, str)
        self.assertEqual(steps, [])


if __name__ == "__main__":
    unittest.main()
