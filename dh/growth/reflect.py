# -*- coding: utf-8 -*-
"""表达自反思（第一期 = 审自己的回复）。

小星定期重读最近说过的话，对照「她此刻是谁」（人设卡/出厂性格/信条/调教）
审查表达是否走样，结论沉淀成一句自我认知（self_narr）——下次对话的性格
段就带着它说话。模仿用户风格是二期，单独立项。

三条防自我强化闸门：
    1. 只写 self_narr——信条/调教/人设卡在这里只读，绝不被自反思改写；
    2. 权重 SELF_REFLECT_WEIGHT（0.55），低于特质里程碑 0.8，自我认知段
       top-3 的竞争可控；
    3. 节奏由 meta 水位 self_reflect_at 控制（SELF_REFLECT_INTERVAL_S）+
       每轮最多 1 条 + claim[:12] 前缀去重（与 consolidate/_maybe_milestone
       同款治理）。

与线程的关系：dh/ 全库零线程（纪律），本模块只提供 review_once(dh,
chat_fn) 纯逻辑——daemon 循环的宿主在 web 层（chat_service._reflect_loop）。
chat_fn(system, user) 由宿主注入（仿 LateExtractor 的构造注入），无 Key 时
宿主侧 configured() 门直接跳过。
"""
import time

from .. import config
from .creed import CreedBook
from .persona import Persona
from .tune import DirectiveBook


def review_once(dh, chat_fn, t=None):
    """自反思一轮：重读最近回复 → 对照人格/信条/调教 → 沉淀一句自我认知。

    返回写下的 claim；没到节奏 / 素材不足 / LLM 出语无值返回 None（诚实
    跳过，不编造）。chat_fn(system, user) -> str 由宿主注入，异常自己兜。"""
    t = time.time() if t is None else t
    store = dh.store
    with store.lock:
        last = store.get_meta("self_reflect_at")
        if last and t - float(last) < config.SELF_REFLECT_INTERVAL_S:
            return None
        # 水位在决定审查时就推进：LLM 出语无值也算「这轮审过了」，
        # 否则失败会在每个循环拍重试成刷屏。get/set 都在锁内——meta 本身
        # 不带锁，锁外写会提前提交聊天线程的在途事务（set_ui 同款坑）
        store.set_meta("self_reflect_at", t)

    # 素材：最近一轮对话原文（用户行+小星行成对看，单独看自己会断章）
    with store.lock:
        rows = store.con.execute(
            "SELECT source, payload FROM obs WHERE kind='told' "
            "AND channel='text' AND source IN ('用户','小星') "
            "ORDER BY obs_id DESC LIMIT ?", (config.SELF_REFLECT_SAMPLE_K,)
        ).fetchall()
    if len(rows) < 4:
        return None                       # 还没聊出足够的样本来审
    transcript = "\n".join("%s：%s" % (r["source"], r["payload"][:120])
                           for r in reversed(rows))

    # 对照材料（只读）：她此刻是谁 + 该守的规矩
    with store.lock:
        persona_text = Persona(dh).summary_text()
        creeds = "；".join(
            r["text"] for r in CreedBook(dh.store).alive()[:5]) or "（暂无）"
        styles = DirectiveBook(dh.store).styles()[:5] or ["（暂无）"]

    sys_p = (
        "你是小星自己的反思通道。根据最近的对话和你的性格设定，只评判"
        "你自己说话的表达方式（长短/语气/口头禅/分寸），不评判对错、"
        "不复述内容、不评价用户。输出一句不超过 30 字的自我认知，"
        "像「我最近回复偏长，要记得收着点」。没有值得记的就只输出：无")
    usr_p = ("【你的性格与规矩】\n%s\n【信条】%s\n【说话风格要求】%s\n\n"
             "【最近对话】\n%s" % (persona_text, creeds, "；".join(styles),
                                  transcript))
    try:
        raw = (chat_fn(sys_p, usr_p) or "").strip()
    except Exception:                     # noqa: BLE001
        return None                       # LLM 侧任何意外都诚实跳过
    claim = raw.strip().strip("\"「」'“”").splitlines()[0].strip() if raw else ""
    if not claim or claim in ("无", "没有", "无需记录") or len(claim) > 40:
        return None                       # 精确匹配：别误杀「无聊时我会…」

    with store.lock:
        if any(claim[:12] == r[1][:12] for r in store.self_narrs()):
            return None                   # 说过了的话不重复记
        store.add_self_narr(claim, config.SELF_REFLECT_WEIGHT, t)
        store.commit()
    return claim
