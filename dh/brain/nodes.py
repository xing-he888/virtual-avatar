# -*- coding: utf-8 -*-
"""主图的节点实现（从 dh/turn.py 迁入）：每个节点做一件事，路由交给 policy。

节点之间的顺序是数据依赖，不是排版：

    guard      锁定   自报家门 / 问句解析（parse_question 唯一一次）
    perceive   锁定   dh.hear + 问句留底 + 可信度  →  **立刻 commit**
    recall     锁定   三路检索一次（collect_context）
    plan       锁定   policy.decide 定路由
    compose    出锁   直接应答或请求事件评价
    affect     锁定   落情绪 + 组装 prompt
    generate   出锁   生成正文
    finish     锁定   自己的话入记忆 + 边界提交 →  commit
    speak      出锁   TTS 派发（丢线程）

"""
import time

from . import policy
from .. import llm_bridge
from ..context import collect_context
from ..core.tick import looks_like_question

# ---------------------------------------------------------------- 小工具
def _ensure_heard(store, hear_out, text, speaker, t, valence=None):
    """问句不断言（tick 跳过 writer），但经历层的原话永远要留底。

    聊天记录重建、时光回溯、补记锚都靠它。没有这一步，CLI 里用户的问句
    一条都不进库——网页端有 `_ensure_heard` 兜着，CLI 从来没兜过。

    valence（审查三轮 F1）：hear 已算出的效价随留底行落库——带情绪的
    问句在 tick 写回步不落 obs，这行是它在成长证据层的唯一一笔；不带
    （问句听成中性 / 小星自己的回话）保持 NULL。
    """
    if not (hear_out.get("obs_ids") or []):
        oid = store.add_obs(t, "told", "text", text, source=speaker,
                            rel=1, seg_bnd=0.0, valence=valence)
        hear_out["obs_ids"] = [oid]
    return hear_out


_PUNCT = policy._PUNCT
# 值后面允许跟着的收尾字：语气词和「了」。除此之外还剩字就是被截断了。
_TAIL_OK = _PUNCT + "了啦吧呢啊哦呀么的啦"


def _trust(text, parsed, dh):
    """正则这次抽得可不可信：trusted / suspect / empty。

    只为两件已实测的失败服务（`LateExtractor` 的启动判据由它决定）：
        1  主语记错人：`张姨说老王出院了` → subject=张姨（应是老王）。
           判据：句中实体 ≥2 且 subject 不是最后提到的那个。
        2  值被词典截断：`老王的电话是协和医院心内科` → value=协和医院。
           判据：value 之后还跟着同句的非标点字符。
    """
    if parsed is None:
        # parse_question 只认问句；陈述句它是 None，但 parse() 能抽出三元组。
        # 不试这一步，「老王住院了」这种正则明明抽对了的句子也会被判 empty
        # 而白跑一次 LLM 补记。
        parsed = dh.ex.parse(text)
        if parsed is None:
            return "empty"
    val = parsed.get("value") or ""
    if not val:
        # parse_question 对陈述句也会返回真值 dict，但 value 是空的
        # （`老王的电话是13800001234` 就是这种）。别据此判 suspect——
        # 再走一次陈述解析，真抽出来了就算数。
        alt = dh.ex.parse(text)
        if alt is not None and alt.get("value"):
            return _trust(text, alt, dh)
        if parsed.get("predicate"):
            # 谓词认出来了、值终究是空：`老王的电话是协和医院心内科`
            # 就是这种——值被词典查丢了。写不出事实，交给 LLM。
            return "suspect"
        return "trusted"
    i = text.find(val)
    if i >= 0:
        tail = text[i + len(val):].strip()
        if tail and tail[0] not in _TAIL_OK:
            return "suspect"
    ents = dh.ex.find_entities(parsed.get("body") or text)
    if len(ents) >= 2 and ents[-1][2] != parsed.get("subject"):
        return "suspect"
    return "trusted"


def _mood(dh):
    st = dh.affect.state
    return dict(p=round(st.p, 3), a=round(st.a, 3), d=round(st.d, 3))


def _disp(dh):
    """当前行为倾向。2 µs，不缓存——缓存要在每次写情绪时失效，不值。"""
    return policy.current_disposition(dh)


# ---------------------------------------------------------------- 节点
def node_guard(dh, st):
    """自报家门 + 教养检测 + 问句解析。问句路由全流程只此一次。"""
    st["t"] = time.time()
    emb = st.get("embodied")
    is_ctrl = False
    if emb and emb.get("is_control"):
        is_ctrl = bool(emb["is_control"](st["text"]))
    st["is_control"] = is_ctrl
    # 具身模式下避免把「我叫小明左转」误当成纯自报家门，提前拦住
    if is_ctrl and emb and emb.get("allow_ack_on_control") is not True:
        st["ack"] = None
    else:
        st["ack"] = llm_bridge.register_owner_if_intro(dh, st["text"])
    st["nurture"] = (dh.growth.detect_nurture(st["text"])
                     if getattr(dh, "growth", None) and not is_ctrl else None)
    st["parsed"] = dh.qrouter.route(st["text"])
    # 会走 LLM 的话先听成中性——情绪改由 LLM 按性格的评价驱动；
    # 词典只在离线/快路径兜底，避免同一件事计两次
    st["will_llm"] = (st.get("llm_chat") is not None
                      and not (st["parsed"] is not None
                               and looks_like_question(st["text"])
                               and not is_ctrl))
    return {}


def node_perceive(dh, st):
    """听见 + 立刻落盘。**这是中断安全的地基**：此后无论发生什么，
    「用户说过这句话」都不会丢。"""
    ho = dh.hear(st["text"], speaker="用户", t=st["t"],
                 valence=0.0 if st["will_llm"] else None)
    _ensure_heard(dh.store, ho, st["text"], "用户", st["t"],
                  valence=ho.get("valence_sourced") or None)
    # 效价来源标记当场捕获进本轮状态（审查 P1-2「一句话至多一个效价
    # 来源」）：随本句 hear 返回值走，node_affect 经 already_sourced
    # 显式传给 apply_appraisal——不挂共享字段，插话覆盖不了上一句的判定
    st["valence_sourced"] = bool(ho.get("valence_sourced"))
    ho["trust"] = _trust(st["text"], st["parsed"], dh)
    dh.store.commit()                      # ← 用户的话在此刻落盘（~200 µs）
    st["hear_out"] = ho
    return {}


def node_recall(dh, st):
    """三路检索一次，结果进 st['ctx']。下游全部消费它，不再自己查。"""
    st["ctx"] = collect_context(dh, st["text"], parsed=st["parsed"],
                                t_now=dh.t)
    return {}


def node_plan(dh, st):
    """先决定走哪条腿，等情绪更新后再组装生成提示词。"""
    st["route"], st["route_why"] = policy.decide(dh, st)   # try_fast/disp 已落回 st
    if st.get("is_control"):
        # 机器人控制指令不被 defer 敷衍吞掉，也不会误进纯事实点查
        st["try_fast"] = False
        if st.get("llm_chat") is not None and st["route"] in ("defer", "fast"):
            st["route"], st["route_why"] = "llm", "具身控制指令：进入动作规划"
        return {}
    if st.get("nurture") and st["route"] != "ack":
        # 教养指令优先于普通对话（仅次于自报家门）：直接应答，性格移动
        # 走证据层在下次巩固生效——渐变，不是开关
        st["route"], st["route_why"] = "nurture", "教养指令：%s%+d" % (
            st["nurture"]["trait"], st["nurture"]["direction"])
        return {}
    return {}


def node_compose(dh, st):
    """不持锁的生成节点。五条腿：ack / defer / fast(点查) / llm(RAG) / offline。

    `defer` 分支是**情绪决定不做**：低唤醒 + 没耐心 + 这句话既解析不出结构
    也没检索到任何东西时，不调 LLM 硬凑。人发困或烦的时候就是这么应的。
    """
    route = st.get("route", "offline")
    emb = st.get("embodied")
    is_ctrl = bool(st.get("is_control"))
    st["actions"] = []
    if route == "ack":
        st["reply"], st["flags"], st["sources"] = st["ack"], [], []
        st["used_memory"], st["stale"], st["cited"] = True, False, []
        st["leg"] = "ack"
        return {}
    if route == "nurture":
        mv = st["nurture"]
        st["reply"] = mv["ack"]
        st["flags"], st["sources"], st["cited"] = [], [], []
        st["used_memory"], st["stale"] = False, False
        st["leg"] = "nurture"
        return {}
    if route == "defer":
        st["reply"] = policy.defer_line(dh, st.get("disp"))
        st["flags"], st["sources"], st["cited"] = [], [], []
        st["used_memory"], st["stale"] = False, False
        st["deferred"] = True
        st["leg"] = "defer"
        return {}
    # fast 与 offline 共用点查腿：route=="fast" 先点查；offline 且句形像
    # 事实问句（try_fast）也先点查——离线模式下记忆问答照常工作
    if st.get("try_fast"):
        with dh.store.lock:
            ans, phr, diag = dh.ask(st["text"], record=False)
        if not ans.abstain:
            srcs = [s for s in (ans.sources or []) if s not in ("用户", "我")]
            st["reply"] = phr
            st["flags"] = diag["conflict_flags"]
            st["sources"] = srcs
            st["stale"] = bool(ans.stale)
            st["cited"] = list(ans.fact_ids or [])
            st["used_memory"] = True
            st["leg"] = "fast_hit"
            return {}
        # 点不中就掉进 LLM——这是原来写成 elif 会漏掉的路径
        if st.get("llm_chat") is None:
            with dh.store.lock:
                st["reply"], meta = llm_bridge.offline_reply(dh, st["text"],
                                                             record=False)
            st["flags"], st["sources"], st["cited"] = [], [], []
            st["used_memory"], st["stale"] = meta["used_memory"], False
            st["leg"] = "fast_fallback_offline"
            return {}
    # L2 问句解析兜底：L0/L1 没路由出来 + 配了 Key + 问句形 + 句里有可查
    # 主体（「我」或实体）→ 问一次老师。解析合法即回填线索（自学习，finish
    # 落库），点查命中就直接答——省掉整趟 RAG，措辞走来源分级。
    # 开放问句（无主体，如「你觉得生活有什么意义」）不问老师——解析必然
    # 失败，白烧一次调用（回归实测抓过）。
    skip_parser = emb and emb.get("skip_question_parser")
    if (not is_ctrl and st.get("llm_chat") is not None and st.get("parsed") is None
            and not (skip_parser and skip_parser(st["text"]))
            and looks_like_question(st["text"])):
        with dh.store.lock:
            has_subject = ("我" in st["text"] or dh.ex.find_entities(st["text"]))
        if has_subject:
            parsed2, ans2 = llm_bridge.llm_route_question(dh, st["llm_chat"],
                                                          st["text"])
            if parsed2 is not None:
                st["learn_hint"] = (parsed2["predicate"], st["text"])
                if not ans2.abstain:
                    disp = st.get("disp") or _disp(dh)
                    srcs = [s for s in (ans2.sources or []) if s not in ("用户", "我")]
                    st["reply"] = ans2.phrase(directness=disp.directness)
                    st["flags"], st["sources"] = [], srcs
                    st["stale"] = bool(ans2.stale)
                    st["cited"] = list(ans2.fact_ids or [])
                    st["used_memory"] = True
                    st["leg"] = "llm_parse_hit"
                    return {}
            # 没答上/没解析出：线索照学（finish 落库），落回完整 LLM
    if st.get("llm_chat") is not None:
        st["generate"] = True
        skip_remote = bool(emb and emb.get("skip_remote_appraisal"))
        if not st.get("valence_sourced") and not skip_remote:
            st["apr"] = llm_bridge.assess_event(
                dh, st["llm_chat"], st["text"], st.get("vision_desc"))
        return {}
    with dh.store.lock:
        st["reply"], meta = llm_bridge.offline_reply(dh, st["text"], record=False)
    st["flags"], st["sources"], st["cited"] = [], [], []
    st["used_memory"], st["stale"] = meta["used_memory"], False
    st["leg"] = "offline"
    return {}


def node_affect(dh, st):
    """LLM 评价落情绪。评价是「对小星自己的冲击」，所以必须在
    自己的话入记忆之前——否则 TTS 用的还是上一轮的情绪。"""
    if st.get("route") == "ack":
        return {}
    llm_bridge.apply_appraisal(dh, st.get("apr"), st["text"],
                               already_sourced=st.get("valence_sourced", False))
    v2_rec = (st.get("ctx") or {}).get("v2_recall")
    if v2_rec and hasattr(dh, "apply_v2_mood_feedback"):
        dh.apply_v2_mood_feedback(v2_rec.get("mood_feedback"))
    if st.get("generate"):
        dh.save_affect()
        dh.store.commit()
        emb = st.get("embodied")
        if emb and emb.get("build_prompt"):
            st["prompt"] = emb["build_prompt"](dh, st)
        else:
            prompt = llm_bridge.build_system_prompt(dh, st["text"], ctx=st["ctx"],
                                                    parsed=st["parsed"])
            if st.get("vision_desc"):
                prompt += "\n\n【你眼睛此刻看到的画面】" + st["vision_desc"]
            st["prompt"] = prompt
    return {}


def node_generate(dh, st):
    """只生成正文，兼容旧模型附带的标签但不再次计入。"""
    if st.get("generate"):
        emb = st.get("embodied")
        if emb and emb.get("generate"):
            try:
                reply, actions = emb["generate"](dh, st)
                st["reply"] = reply
                st["actions"] = list(actions or [])
            except Exception as exc:   # noqa: BLE001  具身失败不吞掉，交给上层安全停车
                st["llm_error"] = "%s: %s" % (type(exc).__name__, str(exc)[:180])
                st["reply"] = ""
                st["actions"] = []
            st["flags"], st["sources"], st["cited"] = [], [], []
            st["used_memory"], st["stale"] = True, False
            st["leg"] = ("llm_error" if st.get("llm_error")
                         else "fast_fallback_llm" if st["route"] == "fast" else "llm")
            return {}
        try:
            raw = (st["llm_chat"](st["prompt"], st["text"]) or "").strip()
        except Exception as exc:       # noqa: BLE001  网络抖动不能杀生成线程：
            st["llm_error"] = str(exc)[:200]   # 回复留空，finish 的离线兜底接住
            raw = ""
        st["raw"] = raw
        st["reply"], _ = llm_bridge.parse_appraisal(raw)
        st["flags"], st["sources"], st["cited"] = [], [], []
        st["used_memory"], st["stale"] = True, False
        st["leg"] = ("llm_error" if st.get("llm_error")
                     else "fast_fallback_llm" if st["route"] == "fast" else "llm")
    return {}


def node_finish(dh, st):
    """自己的话也记 + 边界提交。空回复用离线兜底接住（LLM 偶发空串）。"""
    emb = st.get("embodied")
    if emb and st.get("llm_error"):
        # 机器人模式下失败即停止，不静默回退离线话术也不把空回复记成小星发言
        dh.store.commit()
        return {}
    if not st["reply"]:
        st["reply"], meta = llm_bridge.offline_reply(dh, st["text"],
                                                     record=False)
        st["used_memory"] = meta["used_memory"]
    t2 = time.time() + 0.01
    ho2 = dh.hear(st["reply"], speaker="小星", t=t2)
    _ensure_heard(dh.store, ho2, st["reply"], "小星", t2)
    st["hear_out"]["obs_ids"] = ((st["hear_out"].get("obs_ids") or [])
                                 + (ho2.get("obs_ids") or []))
    # L2 学到的问法线索在这里落库（同一次 commit；学不成不挡回话）
    hint = st.pop("learn_hint", None)
    if hint:
        try:
            dh.qrouter.learn(hint[0], hint[1], t=t2)
        except Exception:                  # noqa: BLE001
            pass
    # 教养经历落证据层（编码强度拉满，下次巩固按归因表生效）
    nv = st.pop("nurture", None)
    if nv:
        try:
            dh.growth.record_nurture({nv["trait"]: float(nv["direction"])}, t=t2)
        except Exception:                  # noqa: BLE001
            pass
    dh.store.commit()                      # 小星的话落盘
    return {}


def node_speak(dh, st):
    """TTS 派发交给调用方（CLI 是丢线程，web 是攒批）。这里只准备参数。"""
    from voice import tone as tone_mod
    sp = dh.affect.outlets()["speech"]
    st["prosody"] = dict(sp, tone=tone_mod.pick_tone(dh.affect.state))
    st["mood"] = _mood(dh)
    return {}


_NODE_FN = dict(guard=node_guard, perceive=node_perceive, recall=node_recall,
                plan=node_plan, compose=node_compose, affect=node_affect, generate=node_generate,
                finish=node_finish, speak=node_speak)
