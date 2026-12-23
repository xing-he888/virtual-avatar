# -*- coding: utf-8 -*-
"""Memory v2 + 前额叶表达克制门控：5 轮连续真实对话实测（严格硬上限 5 次 API 调用）。"""
from collections import deque
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from memory_v2_sandbox.engine import DAY, DynamicMemoryV2
from memory_v2_sandbox.gate import ExpressionGate
from web.llm_client import LLMClient


# 按内容字符计硬上限，系统 1600 + 当前输入 1200 + 历史 6×400。
SYSTEM_CHARS = 1600
USER_CHARS = 1200
HISTORY_CHARS = 400
HISTORY_MESSAGES = 6


class BudgetedLLMClient:
    """硬限额包装器：确保整次实测绝不超过 max_calls 次调用。"""

    def __init__(self, inner, max_calls=5):
        self.inner = inner
        self.max_calls = max_calls
        self.calls = 0

    def configured(self):
        return self.inner.configured()

    def chat_history(self, system_prompt, history_msgs, user_text, timeout=30, temperature=0.5, max_tokens=240):
        if self.calls >= self.max_calls:
            raise RuntimeError(f"已达硬上限 {self.max_calls} 次调用")
        self.calls += 1
        t0 = time.perf_counter()
        messages = [{"role": "system", "content": system_prompt[:SYSTEM_CHARS]}]
        messages.extend({"role": msg["role"], "content": msg["content"][:HISTORY_CHARS]}
                        for msg in deque(history_msgs, maxlen=HISTORY_MESSAGES))
        messages.append({"role": "user", "content": user_text[:USER_CHARS]})
        resp = self.inner.chat_raw(
            messages, timeout=timeout, temperature=temperature, max_tokens=min(240, max_tokens), quick_voice=True,
        )
        msg = resp.choices[0].message
        out = (msg.content or "").strip() or (getattr(msg, "reasoning_content", None) or "").strip()
        ms = (time.perf_counter() - t0) * 1000.0
        print(f"  [LLM #{self.calls}/{self.max_calls}] {ms:.0f} ms | out={len(out)} chars", flush=True)
        return out


def main():
    settings_path = os.path.join(ROOT, "web", "api_settings.local.json")
    raw_llm = LLMClient(settings_path)
    info = raw_llm.masked()
    print("=== Memory v2 + 前额叶表达克制门控｜5 轮连续真实对话实测 ===")
    print(f"模型: {info['model']} | 已配置Key: {info['has_key']} (尾号 {info['tail']})\n")
    if not raw_llm.configured():
        print("未检测到 API Key，无法运行联网实测。")
        return

    llm = BudgetedLLMClient(raw_llm, max_calls=5)
    mem = DynamicMemoryV2(":memory:", prefer_bge=True)
    gate = ExpressionGate(engine=mem, episode_cooldown_s=DAY, global_turn_gap=6, proactive_threshold=0.66)

    t0 = 1_700_000_000.0
    # 预置 4 段跨天经历（本地免费入库 + 睡眠巩固，0 次 API 调用）
    for day, text in [
        (1, "小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。"),
        (3, "同事小陈住在江边附近，平时坐轮渡上班。"),
        (5, "今天暴雨，高速开车差点出事，我现在特别烦下雨。"),
        (8, "我高中同学也叫小陈，明天来找我喝酒，他特爱吃辣。"),
    ]:
        mem.ingest_turn(text, t=t0 + day * DAY, speaker="用户")
    mem.sleep_consolidate(t=t0 + 12 * DAY)
    mem.reset_session()

    sys_base = (
        "你是虚拟人「小星」，说话自然简洁、像熟人朋友（1-3句话以内）。"
        "不要为了证明你记性好而每轮都提旧事；如果下方没有提供具体旧事，就自然陪聊，绝不编造。"
    )

    # 5 轮连续对话（带真实对话历史，不 reset_session，观察门控如何自然克制）
    turns = [
        ("最近压力好大，什么都不想干。", "divergent", -0.65),
        ("外面又下雨了。", "divergent", -0.20),
        ("在家呢，懒得出门。", "divergent", -0.10),
        ("小陈爱吃辣吗？", "convergent", 0.0),
        ("其实今晚安静待着也挺好的。", "divergent", 0.25),
    ]
    chat_hist = deque(maxlen=HISTORY_MESSAGES)
    t_now = t0 + 12 * DAY + 3600
    for i, (q, mode, mood_p) in enumerate(turns, start=1):
        t_cur = t_now + i * 60
        t_r0 = time.perf_counter()
        rec = mem.recall(q, t=t_cur, mode=mode, mood_p=mood_p)
        gated = gate.filter(q, rec, t=t_cur, mood_p=mood_p)
        mem_block = gate.format_prompt_block(gated)
        r_ms = (time.perf_counter() - t_r0) * 1000.0

        sys_prompt = sys_base + ("\n\n" + mem_block if mem_block else "")
        banned = gated["suppressed_reason"] == "do_not_mention"
        if banned:
            chat_hist.clear()
        reply = llm.chat_history(sys_prompt, chat_hist, q)
        spoken_ids = gate.mark_spoken(reply, t=t_cur)
        if not banned:
            chat_hist.append({"role": "user", "content": q[:HISTORY_CHARS]})
            chat_hist.append({"role": "assistant", "content": reply[:HISTORY_CHARS]})

        print(f"\n[第 {i} 轮] (检索+门控 {r_ms:.2f} ms | 放行旧事={len(gated['speakable'])} | 压制原因={gated['suppressed_reason']} | 实际说出记账={spoken_ids})")
        print(f"  用户：{q}")
        if gated["speakable"]:
            print(f"  放行记忆：{[x['text'] for x in gated['speakable']]}")
        print(f"  小星：{reply}")

    print(f"\n=== 实测结束：总计调用 LLM API {llm.calls}/{llm.max_calls} 次 ===")
    mem.close()


if __name__ == "__main__":
    main()
