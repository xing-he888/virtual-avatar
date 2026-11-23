# -*- coding: utf-8 -*-
"""人设卡 → 性格账本：让 LLM 读卡打分，把卡里可量化的性格声明落成特质。

为什么要有这一步：卡全文进提示词只解决「怎么演」，不解决「账本诚实」——
面板写着「外向 +0.80」，卡里写她「装乖内敛」，两边脱节。把卡里的性格
声明解析成 trait 份额（走 directive 账本，与手动调教同一层），面板就能
显示「外向被卡压到 -0.15（卡：温杳装乖）」。

三条纪律：
1. **LLM 只指认不发明**：输出必须带 anchor（卡里逐字原句），六道闸门
   照 tune.py 的 G1 锚定 / G3 白名单 / G5 置信过闸。
2. **幅度比手动调教大**：卡是整段人格声明（相当于一次说了几十句调教），
   单维上限用 `PERSONA_CARD_TRAIT_DELTA`（0.30 = 半个终身漂移钳制），
   不是 TUNE_MAX_DELTA 的 0.12。
3. **可撤销 = 撕卡回收**：份额走 directive 账本（scope='card'），撕卡时
   整批 revoke——卡撒了，账就平了，成长层历史不撒谎。
"""
import json
import re

from .. import config


# ---------------------------------------------------------------- 常量
_TRAITS = ("O", "C", "E", "A", "N")
_TRAIT_LABEL = {"O": "开放", "C": "尽责", "E": "外向", "A": "宜人", "N": "神经质"}


def build_card_prompt(card_text):
    """读卡打分的 system prompt。输出五维闭集 + 逐字锚点 + 置信。"""
    return (
        "你是性格解析器。下面是一段角色扮演人设卡，里面有这个角色的性格"
        "描写。你把**可量化的大五人格倾向**打分出来，用于人格账本对账。\n\n"
        "规则：\n"
        "1. 只能输出五维之一：O 开放 / C 尽责 / E 外向(健谈热情) / "
        "A 宜人(温和体贴) / N 神经质(敏感情绪化)。delta 范围 -0.30 ~ +0.30。\n"
        "2. 每项必须带 anchor：**从卡里逐字复制**的一段性格描写（≤20字），"
        "不许改写。\n"
        "3. 只看性格词：外表/长相/身高/职业/故事情节都不算性格。\n"
        "4. 「表面X实际Y」这类双层人格：以内层（实际）为准打分，"
        "anchor 引内层那句。\n"
        "5. 每项给 conf（0~1）；拿不准就低。最多 5 项。\n\n"
        "只输出 JSON：{\"traits\":[{\"trait\":\"E\",\"delta\":-0.2,"
        "\"anchor\":\"...\",\"conf\":0.9}]}\n\n"
        "人设卡：\n" + (card_text or "")[:2000]
    )


def parse_card_scores(raw, card_text):
    r"""解析 LLM 输出 → 过闸后的 trait 份额列表。坏输出返回空列表。

    兜底：deepseek 推理模型偶发先输出一段英文推理文本再给 JSON，
    `re.search(r"\{.*\}")` 贪婪匹配能跨过推理段直接命中 JSON（前提是
    推理段里没有成对花括号——概率低，且解析失败就空列表，安全）。"""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return []
    data = None
    for attempt in (m.group(0),):
        try:
            data = json.loads(attempt)
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        return []
    flat = re.sub(r"\s+", "", card_text or "")
    out = []
    for it in (data.get("traits") or [])[:5]:
        if not isinstance(it, dict):
            continue
        trait = str(it.get("trait") or "").strip().upper()
        if trait not in _TRAITS:
            continue
        try:
            delta = float(it.get("delta"))
        except (TypeError, ValueError):
            continue
        delta = max(-0.30, min(0.30, delta))
        anchor = str(it.get("anchor") or "")
        # G1 锚定：anchor 必须能在卡里找到（去空白比对）
        if not anchor or re.sub(r"\s+", "", anchor) not in flat:
            continue
        try:
            conf = float(it.get("conf", 0))
        except (TypeError, ValueError):
            conf = 0
        if conf < 0.6:
            continue
        out.append(dict(trait=trait, delta=delta, anchor=anchor,
                        conf=round(conf, 2)))
    return out


def apply_card_traits(dh, scores, t):
    """把打分结果落进 directive 账本（scope='card'），并经 tutor 立即生效。

    返回 dict(applied, note)。与手动调教的区别：key 前缀 `card:`，撕卡时
    按 scope 整批回收。"""
    if not scores:
        return dict(applied=[], note="卡里没有可量化的性格声明")
    from .tune import DirectiveBook
    from ..limbic.persona import Persona
    book = DirectiveBook(dh.store)
    # 卡是覆盖式：贴新卡前先回收旧卡的份额（账面不累计——重贴 4 次就是
    # 4 份 -0.27 会把「卡份额」虚报到 -1.1，实际值已被钳住但账面撒谎）
    with dh.store.lock:
        for r in book.live_rows():
            if (r["source"] or "") == "card":
                book.revoke(r["id"], t=t, source="card_replaced")
        dh.store.commit()
    moves = {}
    applied = []
    for s in scores:
        key = "card:%s:%s" % (s["trait"], s["anchor"][:12])
        with dh.store.lock:
            book.record([dict(kind="trait", trait=s["trait"],
                              delta=s["delta"], why=s["anchor"])],
                        "人设卡：" + s["anchor"][:30], t=t, source="card")
            dh.store.commit()
        moves[s["trait"]] = moves.get(s["trait"], 0.0) + s["delta"]
        applied.append(s)
    # 同维多条合并后再动账（避免多次 update 顶来顶去）
    moves = {k: max(-0.30, min(0.30, v)) for k, v in moves.items()}
    res = Persona(dh).tutor(moves, t=t, key="card")
    return dict(applied=applied, tutor=res,
                note="、".join("%s%+.2f(%s)" % (_TRAIT_LABEL[s["trait"]],
                                               s["delta"], s["anchor"][:8])
                               for s in applied))


def revoke_card_traits(dh, t):
    """撕卡时整批回收卡带来的特质份额（scope='card' 的活行全部 revoke）。

    ⚠ 缓存失效必须作用在 Persona 持有的那个实例上：persona.directives
    是长生命周期实例，新建 DirectiveBook 再 invalidate 只清自己的
    _memo，面板/特质和仍会读到旧缓存（「撕了卡份额还在」的假账）。"""
    persona = getattr(dh, "growth", None)
    book = getattr(persona, "directives", None)
    if book is None:
        from .tune import DirectiveBook
        book = DirectiveBook(dh.store)
    n = 0
    with dh.store.lock:
        for r in book.live_rows():
            # live_rows 返回 sqlite3.Row（不是 dict）：下标取，不用 .get
            if r["source"] == "card":
                book.revoke(r["id"], t=t, source="card_clear")
                n += 1
        dh.store.commit()
    book.invalidate()          # 写入后统一失效（revoke 内部那次只清它新建的？——不，revoke 用同一实例，这里冗余但便宜）
    if n:
        # 份额回收后把特质拉回「无卡基准」：重算基线
        if persona is not None:
            persona._sync_baseline()
    return n
