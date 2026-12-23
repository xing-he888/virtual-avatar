# -*- coding: utf-8 -*-
"""Memory v2 接入 DigitalHuman 主链路端到端离线回归测试。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dh.context import collect_context, render_memory_block
from dh.core.tick import DigitalHuman
from dh.memory.store import MemoryStore

DAY = 86400.0


def test_memory_v2_integration():
    dh = DigitalHuman(store=MemoryStore(":memory:"), seed=42)
    assert dh.memory_v2 is not None, "DigitalHuman 应自动初始化 memory_v2"
    assert dh.memory_v2_gate is not None, "DigitalHuman 应自动初始化 memory_v2_gate"

    t0 = 1_700_000_000.0
    # 1. 写入跨天开放经历 + 精确事实
    dh.hear("小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。", speaker="用户", t=t0 + 1 * DAY)
    dh.hear("今天暴雨，高速开车差点出事，我现在特别烦下雨。", speaker="用户", t=t0 + 5 * DAY)
    dh.hear("我高中同学也叫小陈，明天来找我喝酒，他特爱吃辣。", speaker="用户", t=t0 + 8 * DAY)
    dh.hear("老王的电话是13800138000。", speaker="用户", t=t0 + 9 * DAY)

    # 2. 精确事实点查继续由旧 fact 通道稳稳接住
    ans, phrased, _ = dh.ask("老王电话多少", t=t0 + 10 * DAY, record=False)
    assert "13800138000" in phrased, f"精确点查失败: {phrased}"

    # 3. 离线空闲巩固同步触发 memory_v2.sleep_consolidate
    idle_out = dh.idle(t=t0 + 12 * DAY)
    assert idle_out.get("memory_v2_sleep") is not None, "idle() 应触发 memory_v2 睡眠巩固"

    # 4. 明确追问人物属性 → 绕过冷却，记忆块带出正确人称标注
    ctx_q = collect_context(dh, "小陈爱吃辣吗？", t_now=t0 + 12 * DAY + 60)
    block_q = render_memory_block(dh, ctx_q)
    assert ctx_q.get("v2_gated", {}).get("explicit_query") is True
    assert "吃辣" in block_q and "用户曾说过" in block_q, f"未带出正确记忆块: {block_q}"

    # 5. 小星回话经 hear(..., speaker="小星") 自动触发实际说出记账
    dh.hear("你高中同学小陈特爱吃辣。", speaker="小星", t=t0 + 12 * DAY + 70)

    # 6. 禁提指令触发屏蔽
    ctx_forbid = collect_context(dh, "别再提高速开车的事了", t_now=t0 + 12 * DAY + 120)
    assert ctx_forbid.get("v2_gated", {}).get("speakable") == [], "禁提指令必须拦截放行"

    # 7. 有界情绪反馈
    p_before = dh.affect.state.p
    dh.apply_v2_mood_feedback({"delta_p": 0.99, "delta_a": 0.99})
    assert abs(dh.affect.state.p - p_before) <= 0.121, "触景生情反馈必须受硬上限约束"

    print("PASS: test_memory_v2_integration")


def test_web_mood_feedback():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from web.chat_service import ChatServer
    from dh.llm_bridge import build_system_prompt

    with TemporaryDirectory() as tmp:
        app = ChatServer(store_path=os.path.join(tmp, "chat.db"), idle_seconds=0)
        dh = app.dh
        recall = dh.memory_v2.recall
        feedback = {"delta_p": 0.08, "delta_a": 0.04}
        states = []

        def recalled(*args, **kwargs):
            result = recall(*args, **kwargs)
            result["mood_feedback"] = feedback
            states.append(dh.affect.state)
            return result

        def prompt(*args, **kwargs):
            states.append(dh.affect.state)
            return build_system_prompt(*args, **kwargs)

        try:
            with patch.object(app.llm, "configured", return_value=True), \
                 patch.object(app.llm, "chat", return_value=""), \
                 patch.object(app, "_late_extract", return_value=None), \
                 patch.object(app, "_assess_event", return_value=None), \
                 patch.object(app, "_run_voice_agent", return_value=("好呀。", [])), \
                 patch.object(dh.memory_v2, "recall", side_effect=recalled) as calls, \
                 patch("web.chat_service.build_system_prompt", side_effect=prompt):
                app.on_chat("陪我聊聊下雨天在窗边画画的感觉吧")
                calls.assert_called_once()
                before, after = states
                assert abs(after.p - before.p - 0.08) < 1e-6
                assert abs(after.a - before.a - 0.04) < 1e-6
        finally:
            app.stop()
    print("PASS: test_web_mood_feedback")


if __name__ == "__main__":
    test_web_mood_feedback()
    test_memory_v2_integration()
