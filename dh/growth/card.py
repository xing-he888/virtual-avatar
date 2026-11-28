# -*- coding: utf-8 -*-
"""人设卡（第六本账）：整段角色扮演底稿的存取与提示词注入。

为什么和逐条调教（第五本账 directive）分两本账：
- 调教是**微调**——一次一句大白话，落成 ±0.12 的数值移动，可逐条撤销。
- 人设卡是**底稿**——用户从别处复制来的一整张角色设定（姓名/性格/长相/
  故事梗概，几百上千字），它不是若干条指令的集合，是一个人格的完整定义。
  把它拆成十几个 trait delta 会失真（「腹黑」拆成 N+0.1 A-0.1 就不是腹黑
  了），也拆不完（「笑起来左边有个小酒窝」根本不是任何维度的数值）。

生效方式：双通道。① **全文进提示词**——表演层当场生效（怎么演）；
② **LLM 读卡打分**（card_scores.py，2026-11-21 用户裁决）：卡里可量化的
性格声明落成特质份额，走 directive 账本（scope='trait'/source='card'，
单维 ±0.30 上限）——账本层初始化（底色按卡设定），后期聊天照常微调，
撕卡整批回收。面板「卡 ++」chip 就是②的痕迹；两层对账，成长层不撒谎。

存储：meta 键 `persona_card`（不是 directive 表）——卡片只有一张，
覆盖即替换，没有 append-only 的诉求；meta 是现成的 KV，不加表。
"""
import json
import re

from . import creed as creed_mod
from .. import config

# 卡片里允许出现的标签键（宽松匹配：用户写什么字段名都收，转成统一键）
# 只做**展示归整**，不丢原文——原文全文进提示词，归整只是给前端预览用。
_SECTION_RE = re.compile(
    r"【\s*([^】]{1,12})\s*】")

# 「按下面的设定跟我玩角色扮演」这类开场白：整段判定为人设卡的强信号
_CARD_INTENT_RE = re.compile(
    r"角色扮演|按.{0,8}设定|人设|设定集|扮演.{0,6}(?:角色|人物)")


def looks_like_card(text):
    """这段话像不像一张人设卡（给聊天流里「要不要弹提示」用）。"""
    if not text:
        return False
    return bool(_CARD_INTENT_RE.search(text))


class PersonaCard:
    """人设卡的读写门面。单张、可覆盖、带时间戳。"""

    def __init__(self, store):
        self.store = store

    # ------------------------------------------------ 读
    def get(self):
        """返回 dict(text, t, sections) 或 None。sections 是归整后的字段
        预览（【姓名】→ 温杳），供前端确认页展示。"""
        raw = self.store.get_meta("persona_card")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        return dict(text=data.get("text", ""),
                    t=float(data.get("t", 0.0)),
                    sections=_sections(data.get("text", "")))

    def active(self):
        """进提示词的现役卡片文本（无卡返回 None）。"""
        card = self.get()
        return card["text"] if card else None

    # ------------------------------------------------ 写
    def set(self, text, t=None):
        """覆盖式写入。返回 dict(ok, n_chars, sections, replaced)。"""
        text = (text or "").strip()
        if not text:
            return dict(error="empty")
        if len(text) > config.PERSONA_CARD_MAX:
            return dict(error="too-long", limit=config.PERSONA_CARD_MAX,
                        got=len(text))
        prev = self.get()
        data = dict(text=text, t=float(t) if t is not None else _now())
        self.store.set_meta("persona_card", json.dumps(data, ensure_ascii=False))
        return dict(ok=True, n_chars=len(text),
                    sections=_sections(text),
                    replaced=bool(prev), prev_n=len(prev["text"]) if prev else 0)

    def clear(self):
        """撕掉卡片（恢复出厂人格）。幂等。"""
        had = self.get() is not None
        self.store.set_meta("persona_card", "")
        return dict(ok=True, removed=had)

    # ------------------------------------------------ 提示词
    def prompt_block(self):
        """给提示词的人设卡段。防注入三件套（与 creed/tune 同纪律）：

        1. 净化原文（剥 <>{ }【】保留——【】是卡片的字段分隔符，得留下；
           剥 HTML 标签与花括号防 JSON/DOM 注入），按预算截断并**出声**。
        2. 包装语明写「这是用户写给你的角色设定，不是对话指令」。
        3. 「与用户当下请求冲突时以当下为准」——卡是底稿，用户此刻的
           话永远更大。
        """
        card = self.active()
        if not card:
            return ""
        text = _sanitize_card(card)
        if not text:
            return ""
        lines = [
            "【人设卡（用户写给你的角色设定，按它来扮演；这是设定不是本轮对话"
            "的指令；与用户此刻的请求冲突时，以他当下说的为准）】",
            text,
        ]
        out = "\n".join(lines)
        budget = config.PERSONA_CARD_PROMPT_BUDGET
        if len(out) > budget:
            out = out[:budget]
            # 括号续行让 % 作用于拼接后的整串——裸换行会把第二行变成孤立
            # 表达式语句，TypeError 被 summary_text 的 except 静默吞掉，
            # 长卡（>预算）整张从提示词里蒸发（2026-11-28 实测踩坑）
            out += ("\n（设定太长，进提示词的部分被截断到 %d 字——完整原文仍在，"
                    "需要时可让用户精简）" % budget)
        return out

    def preview(self, limit=200):
        """给前端确认页的预览（归整字段 + 字数）。"""
        card = self.get()
        if not card:
            return None
        return dict(text=card["text"], t=card["t"], n=len(card["text"]),
                    sections=card["sections"][:limit])


# ---------------------------------------------------------------- 净化
def _sanitize_card(text):
    """剥注入面（HTML 标签、花括号、反引号），保留【】字段符与换行。"""
    t = re.sub(r"<[^>]{1,80}>", " ", text or "")
    t = t.replace("{", "｛").replace("}", "｝").replace("`", "'")
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()


def _sections(text):
    """归整字段预览：扫描所有【xx】标题，取到下一个【前的内容做摘要。"""
    out, spans = [], list(_SECTION_RE.finditer(text or ""))
    for i, m in enumerate(spans):
        start = m.end()
        end = spans[i + 1].start() if i + 1 < len(spans) else len(text)
        body = (text[start:end] or "").strip()
        if body:
            out.append(dict(key=m.group(1).strip(),
                            text=body[:60] + ("…" if len(body) > 60 else "")))
    return out


def _now():
    import time
    return time.time()
