# -*- coding: utf-8 -*-
"""文本调教（成长层第五本账）：一段大白话 → 结构化指令 → 真的改变他。

为什么不复用 nurture（dh/growth/persona.py 的 detect_nurture）：
nurture 只有 7 条正则、单维、首个命中即 break，而且是「对话里顺口一句」
的猜测——必须靠证据门槛与巩固延迟缓冲误判。调教是用户在面板上显式写一段
话、看草案、按保存，已经解析成数值的结构化意图：**没有误判，就没有理由
让用户等**。两条路并存：对话走 nurture 慢路，面板走 directive 快路。

三层账本分工（一本账 = 一种「怎么判断/怎么反应」）：
    creed      管「怎么判断」——价值观、态度（已在 creed.py）
    directive  管「怎么反应」——五维特质的临时增量（trait）、
               行为面的直给偏置（face）、说话风格的措辞条目（style）
    obs        管「发生过什么」

解析纪律（六道闸门，照 dh/extract/llm.py 五道闸门同款思路）：
    G1 锚定    每一项必须带一段**原文里真的存在**的 quote，否则作废——
               这一条挡掉的是模型「发明一条听起来对的指令」
    G2 定向    锚所在分句必须是对小星的祈使/陈述（你要/别/以后/说话…）
    G3 白名单  特质 ∈ OCEAN、行为面 ∈ FACE_NAMES、风格 id ∈ STYLE_REGISTRY
    G4 极性    关键词路用否定窗判方向（「别那么敏感」是 N 降不是升）
    G5 置信    分账定阈：特质/行为面 ≥ TUNE_MIN_CONF，风格 ≥ TUNE_MIN_CONF_STYLE
    G6 边界    信条让位——同一分句只进一本账（creed.detect 命中就走信条）

三条不变量：
    锚不落地即作废 / 两条账不混 / 截断必须出声（请求 X、生效 Y、剩余 Z
    三个数都进回执，不静默截断成「看起来成功了」）。
"""
import json
import re
import unicodedata

from .. import config
from .creed import CREED_MAX_TEXT, _SPLIT_CLAUSE, normalize as _creed_normalize
from .creed import sanitize as _creed_sanitize
from .traits import TRAIT_LABEL, TRAIT_NAMES

# ------------------------------------------------ 行为面（闭集）
# 只有 face_bias() 真的产出的三个面 + PAD 里的三个面。
# 前三个是「性格派生」的慢偏置（Persona.face_bias），后三个是情绪直给——
# 调教能改的是「他这个人平时什么分寸」，所以只开放前三个的直给偏置；
# 后三个（directness/focus/mood）由情绪决定，动它们等于篡改情绪本体。
FACE_NAMES = ("talkativeness", "patience", "breadth")
FACE_LABEL = {
    "talkativeness": "话多话少",
    "patience": "耐性",
    "breadth": "联想宽窄",
}

# ------------------------------------------------ 说话风格条目（闭集）
# id → (规则原文, 关键词)。规则是进提示词的可执行一句，比用户原话更准确；
# 无 Key 时只能原样收用户原话（verbatim=True），不猜他的意思。
STYLE_REGISTRY = {
    "brevity": ("回复尽量短，一两句说完，不展开不举例",
                r"(?:说话|回复|答|说)(?:得)?(?:短|简洁|简练|干练)|少说|别啰嗦|别废话|话少"),
    "no_exclamation": ("句末不加感叹号，也不用它加强语气",
                       r"感叹号|别(?:那么)?激动|不要(?:那么)?激动"),
    "no_personal_probe": (
        "不主动追问用户的私事（家庭、收入、健康、感情），他愿意说再说",
        r"别(?:老|总是)?追问|不要(?:老)?问(?:我)?(?:的)?(?:私事|隐私|家事)"),
    "admit_ignorance": ("不知道就直说不知道，不编不猜不圆场",
                        r"不(?:懂|知道)就(?:说|直说)|别装(?:懂|知道)|别编|不(?:要)?编"),
    "direct_negation": ("不同意就直接说不认同，不用绕弯子",
                        r"直接(?:说|反驳|拒绝)|别(?:绕|拐弯)|不要(?:绕|拐弯)"),
    "no_emoji": ("不用 emoji 和颜文字", r"emoji|表情包|颜文字|别用表情"),
    "plain_words": ("用大白话，不堆术语和书面语",
                    r"大白话|别(?:用)?术语|说人话|别文绉绉|通俗"),
    "no_trailing_question": ("说完就停，句尾不要反问",
                             r"别(?:反|再)问|不要反问|别(?:老)?问(?:我)?(?:反问)|说完就停"),
    "one_question": ("一次只问一个问题", r"一次只问|别(?:连着|一直)问|一个问题"),
    "no_apology": ("不用道歉，直接说事", r"别道歉|不用道歉|不要道歉|别老说对不起"),
    "no_paraphrase": ("不要复述我说的话，直接接话",
                      r"别复述|不要复述|别重复我|别(?:老)?重复"),
    "calm_tone": ("口气平一点，不夸张不煽情", r"冷静|平(?:静|淡)|别(?:那么)?激动|不煽情|别夸张"),
}

# ------------------------------------------------ Tier0 关键词表（无 Key 兜底）
# 结构：(kind, target, 正向词模式, 反向词模式)
# 极性由「命中位置前面的否定窗」判——不是靠词表里写两遍。
TUNE_LEXICON = [
    # ---- 特质：五维正反向
    ("trait", "E", r"活泼|开朗|外向|话多|热情|主动|健谈|多说话|多说点",
     r"内敛|话少|安静|沉稳|沉默|少说话|管住嘴"),
    ("trait", "A", r"温柔|友善|体贴|耐心|和气|好说话|柔和",
     r"强硬|锋利|凶|强势|有棱角|直接点|尖一点"),
    ("trait", "N", r"敏感|细腻|多愁|情绪化",
     r"皮实|坚强|抗压|不太敏感|淡定|稳住|不慌"),
    ("trait", "C", r"认真|踏实|靠谱|上心|负责|仔细|走心",
     r"马虎|随便|别那么较真|别较真"),
    ("trait", "O", r"好奇|博学|见多识广|爱学|想多懂|多了解",
     r"保守|别瞎打听|别乱想|别琢磨"),
    # ---- 行为面
    ("face", "talkativeness", r"话多|多说|主动|活泼|健谈|爱说话|多聊",
     r"话少|少说|安静|简短|短一点|别啰嗦|别废话|别多说|收着说"),
    ("face", "patience", r"耐心|别急|慢慢来|耐着|沉住气",
     r"直接点|别绕|快一点|干脆|别磨"),
    ("face", "breadth", r"多联想|想开点|发散|多举例子|多扯",
     r"别扯远|聚焦|说重点|别发散|别跑题|别扯"),
]
# 否定窗：命中位置前 N 字内出现这些词 → 方向取反
_NEG_WINDOW = 6
_NEG_RE = re.compile(r"别|不要|不用|少|甭|不许|别再|不那么|不")

# 幅度词：同一 target 多句取 |delta| 最大，不求和（避免一句话被算两次）
_AMP_SMALL = re.compile(r"一点|稍微|有点|些")
_AMP_LARGE = re.compile(r"很|特别|非常|尽量|必须|一定|彻底|极其")

# 定向标记（G2）：锚所在分句必须像「对小星说的话」
_DIRECTED = re.compile(
    r"(?:你|小星)|以后|今后|说话|回复|回答|(?:别|不要|不用|少|多|给我|要|得|应该)")

# 从句切分：与 creed 同一份（防两处漂移）
_CLAUSE = _SPLIT_CLAUSE


def _clip(v, lo, hi):
    return float(max(lo, min(hi, float(v))))


def _norm_key(s):
    """去重键：复用 creed 的 normalize（NFKC + 去空白 + 去首尾标点）。"""
    return _creed_normalize(s or "")


def _clean(s, limit=None):
    """进账/进提示词的文本：复用 creed 的净化（剪掉能伪造指令的字符）。"""
    out = _creed_sanitize(s or "")
    if limit is not None:
        out = out[:limit]
    return out


def _clauses(text):
    """把一段话切成非空分句（保留原文顺序，供逐句归属）。"""
    return [c.strip() for c in _CLAUSE.split(text or "") if c.strip()]


def _anchored(anchor, text):
    """G1：锚必须在原文里真的存在（去空白后比对，容忍用户多打空格）。"""
    a = (anchor or "").strip()
    if not a:
        return False
    if a in (text or ""):
        return True
    squashed = re.sub(r"\s+", "", text or "")
    return re.sub(r"\s+", "", a) in squashed


def _directed(anchor):
    """G2：锚所在分句像不像「对小星说的话」。"""
    return bool(_DIRECTED.search(anchor or ""))


def _polarity(anchor, pos_re, neg_re, window=_NEG_WINDOW):
    """G4：判方向。返回 +1 / -1 / 0。

    正向词命中且前置窗里没有否定词 → +1；
    前置窗里有否定词 → -1（「别那么敏感」= N 降）；
    反向词命中 → -1；反向词命中但前置窗有否定 → +1（「别那么内敛」= E 升）。
    """
    m = re.search(pos_re, anchor or "")
    if m:
        head = (anchor or "")[:m.start()][-window:]
        return -1 if _NEG_RE.search(head) else +1
    m = re.search(neg_re, anchor or "")
    if m:
        head = (anchor or "")[:m.start()][-window:]
        return +1 if _NEG_RE.search(head) else -1
    return 0


def _amplitude(anchor, small=0.05, base=0.10, large=0.15):
    if _AMP_LARGE.search(anchor or ""):
        return large
    if _AMP_SMALL.search(anchor or ""):
        return small
    return base


# ================================================ 账本
class DirectiveBook:
    """调教账本的读写门面。读侧聚合三层（特质/行为面/风格），写侧 append-only。

    读侧为什么要缓存：directive_live() 被 face_directive() 调，face_directive()
    被 disposition() 调，disposition() 每轮被调 2~4 次（build_system_prompt /
    tick 第 2 步 / context / policy）。给读路径加锁会让每轮对话抢 4 次锁，
    与「store.lock 只锁记忆读写」相悖。缓存失效点只有一个——写入时显式
    invalidate()：**只有 directive 写入会改变 directive_live() 的结果**，
    空闲巩固线程只碰 calib 与 obs，所以「写入时失效」是完备的。
    """

    def __init__(self, store):
        self.store = store
        self._memo = None
        self._memo_t = 0.0

    # ------------------------------------------------ 缓存
    def invalidate(self):
        self._memo = None

    def _live(self, now=None):
        now = now if now is not None else _now()
        # 缓存里存的是行，到期判定照 now 就地做（不查库）。为了让「到期」
        # 在长期不写库的情况下也能生效，缓存命中也重新过滤一遍。
        if self._memo is None:
            self._memo = self.store.directive_live(now)
            self._memo_t = now
        return [r for r in self._memo
                if r["expires_t"] is None or r["expires_t"] > now]

    # ------------------------------------------------ 读侧聚合
    def live_rows(self, now=None):
        return list(self._live(now))

    def trait_sum(self, now=None):
        """当前生效调教对五维的累计贡献（{trait: delta}）。

        不乘阶段学习率、不夹钳制——这是「纯调教份额」，用来解释「为什么
        特质条到顶了」：E 0.50 + 调教 0.08 + 经历 0.14 = 0.72，上限 0.80。
        """
        out = {n: 0.0 for n in TRAIT_NAMES}
        for r in self._live(now):
            if r["scope"] != "trait":
                continue
            try:
                p = json.loads(r["payload"])
            except ValueError:
                continue
            name = r["target"]
            if name not in out:
                continue
            out[name] += float(p.get("deltas", {}).get(name, 0.0)) * float(r["strength"])
        return out

    def face_bias(self, now=None):
        """当前生效调教对三个行为面的直给偏置。缺项不出现。"""
        out = {}
        for r in self._live(now):
            if r["scope"] != "face":
                continue
            try:
                p = json.loads(r["payload"])
            except ValueError:
                continue
            v = float(p.get("faces", {}).get(r["target"], 0.0)) * float(r["strength"])
            if abs(v) > 1e-12:
                out[r["target"]] = out.get(r["target"], 0.0) + v
        return {k: _clip(v, -1.0, 1.0) for k, v in out.items()}

    def styles(self, now=None, max_n=None):
        """当前生效的说话风格条目（文本列表，按强度降序）。"""
        rows = [r for r in self._live(now) if r["scope"] == "style"]
        rows.sort(key=lambda r: (-float(r["strength"]), -float(r["t"])))
        out = []
        for r in rows:
            try:
                p = json.loads(r["payload"])
            except ValueError:
                continue
            for s in p.get("styles") or []:
                s = _clean(s, config.TUNE_STYLE_MAX_TEXT)
                if s and s not in out:
                    out.append(s)
        return out[:max_n] if max_n else out

    # ------------------------------------------------ 写侧
    def _next_strength(self, key, source_note="restate"):
        """同 key 重说 = 强度上调（不是插一条语义重复的新指令）。"""
        prev = None
        for r in self.store.directive_rows():
            if r["key"] == key:
                prev = r
                break
        if prev is None or prev["strength"] <= 0 or prev["state"] != "active":
            return 1.0, "new"
        return min(1.0, float(prev["strength"]) + 0.1), source_note

    def record(self, items, text, t=None, source="user"):
        """把一批已通过闸门的条目落账。返回 [(kind, id, text)]。

        每一项一行 directive——不是一次一份大载荷：撤销要能逐条撤
        （「不要用感叹号」撤掉，「话少一点」留着）。
        """
        t = _now() if t is None else float(t)
        applied = []
        for it in items:
            kind = it["kind"]
            if kind == "trait":
                name = it["trait"]
                key = _norm_key("trait:%s:%s" % (name, it.get("why") or name))
                payload = dict(deltas={name: float(it["delta"])})
                scope, target = "trait", name
                label = "%s %+.2f" % (TRAIT_LABEL.get(name, name), float(it["delta"]))
            elif kind == "face":
                name = it["face"]
                key = _norm_key("face:%s:%s" % (name, it.get("why") or name))
                payload = dict(faces={name: float(it["delta"])})
                scope, target = "face", name
                label = "%s %+.2f" % (FACE_LABEL.get(name, name), float(it["delta"]))
            elif kind == "style":
                sty = _clean(it["text"], config.TUNE_STYLE_MAX_TEXT)
                if not sty:
                    continue
                key = _norm_key("style:%s" % sty)
                payload = dict(styles=[sty], rule=_clean(it.get("rule") or sty, 80))
                scope, target = "style", "style"
                label = sty
            else:
                continue
            strength, note = self._next_strength(key)
            rid = self.store.directive_insert(
                key, _clean(text, 80), json.dumps(payload, ensure_ascii=False),
                scope, target, strength, source, note=note, t=t,
                state="active", expires_t=it.get("expires_t"))
            applied.append(dict(kind=kind, id=int(rid), text=label,
                                strength=round(strength, 2)))
        if applied:
            self.invalidate()
        return applied

    def revoke(self, row_id, t=None, source="user"):
        """撤销一条：插一行 state='retired', strength=0.0。

        state 承载「用户意志」，strength 承载「生效量」——两件正交事实，
        不能合并成 0：到期（expired）与撤销（retired）的回执、面板分组、
        能否一键续期全都不同。

        幂等：已撤销/不存在返回 revoked=False，不抛错（照 forget 的纪律）。
        """
        t = _now() if t is None else float(t)
        row = None
        for r in self.store.directive_rows():
            if int(r["id"]) == int(row_id):
                row = r
                break
        if row is None or row["state"] != "active" or row["strength"] <= 0:
            return dict(ok=False, revoked=False, id=int(row_id))
        try:
            payload = json.loads(row["payload"])
        except ValueError:
            payload = {}
        self.store.directive_insert(
            row["key"], row["text"], json.dumps(payload, ensure_ascii=False),
            row["scope"], row["target"], 0.0, source, note="retract:exact",
            t=t, state="retired", expires_t=None)
        self.invalidate()
        return dict(ok=True, revoked=True, id=int(row_id), kind=row["scope"],
                    text=row["text"], reverted="prompt-only",
                    note="已停止继续教这条；已经长出来的部分撤不回来")

    # ------------------------------------------------ 面板
    def panel_list(self, now=None, limit=40):
        """给前端的列表：state 是**声明值**，live 是**实际是否生效**。

        两者必须都给：到期判定在读侧做、补写终态行由巩固线程 opportunistically
        做——巩固线程几小时不醒时，行会显示 state='active' 但实际已失效。
        前端按 live 灰显，不能按 state。
        """
        now = _now() if now is None else float(now)
        out = []
        for r in self.store.directive_rows()[:limit]:
            try:
                payload = json.loads(r["payload"])
            except ValueError:
                payload = {}
            live = (r["state"] == "active" and float(r["strength"]) > 0
                    and (r["expires_t"] is None or float(r["expires_t"]) > now))
            out.append(dict(id=int(r["id"]), key=r["key"], text=r["text"],
                            scope=r["scope"], target=r["target"],
                            target_label=(TRAIT_LABEL.get(r["target"])
                                          or FACE_LABEL.get(r["target"])
                                          or r["target"]),
                            strength=round(float(r["strength"]), 2),
                            source=r["source"], note=r["note"],
                            t=float(r["t"]), state=r["state"], live=live,
                            expires_t=r["expires_t"],
                            payload=dict(deltas=payload.get("deltas"),
                                         faces=payload.get("faces"),
                                         styles=payload.get("styles"),
                                         rule=payload.get("rule"))))
        # 生效的排前面，其余按时间倒序（row 已按 t DESC）
        out.sort(key=lambda d: (0 if d["live"] else 1))
        return out


def _now():
    import time
    return time.time()


# ================================================ 解析器
class Tuner:
    """一段自然语言 → 草案（不落库）。两个档位：Tier0 关键词 / Tier1 LLM。

    Tier0 永远可用（无 Key、网关挂、模型抽风）；Tier1 只是覆盖得更准。
    降级不是「失败」，是「这次只能听懂一部分」——degraded 里明写缺哪类。
    """

    def __init__(self, llm_chat=None, store=None):
        self.llm_chat = llm_chat
        self.store = store
        self.book = DirectiveBook(store) if store is not None else None

    # ------------------------------------------------ 入口
    def parse(self, text):
        text = (text or "").strip()
        if not text:
            return dict(error="empty")
        if len(text) > config.TUNE_TEXT_MAX:
            return dict(error="too-long", limit=config.TUNE_TEXT_MAX, got=len(text))
        draft = dict(traits=[], faces=[], styles=[], creeds=[],
                     unparsed=[], duplicates=[], echo=text[:80],
                     source="keyword", degraded=None)
        # 信条边界（G6）：先把「怎么判断」那一类分出去，剩下的才归反应层
        creed_span = self._take_creed(text, draft)
        rest = text
        if creed_span:
            for s in creed_span["spans"]:
                rest = rest.replace(s, " ")

        items, gaps = [], []
        if self.llm_chat is not None:
            try:
                items, gaps = self._parse_llm(text, rest)
                draft["source"] = "llm"
            except Exception:                    # noqa: BLE001
                items, gaps = [], [c for c in _clauses(rest)]
                draft["degraded"] = dict(mode="keyword", reason="llm-failed",
                                         missing=["faces", "styles.rule"])
        else:
            draft["degraded"] = dict(mode="keyword", reason="no-api-key",
                                     missing=["faces", "styles.rule"])
        if draft["source"] != "llm":
            k_items, k_gaps = self._parse_keyword(rest)
            items = k_items
            gaps = k_gaps

        self._split_items(items, draft)
        # 未解析的：模型/词表都没认领的分句
        claimed = {it.get("why") for it in draft["traits"] + draft["faces"]}
        claimed |= {it.get("why") for it in draft["styles"]}
        for g in gaps:
            if g and g not in claimed:
                draft["unparsed"].append(dict(text=g, why="没听出具体要改成什么样"))
        self._dedupe(draft)
        return draft

    # ------------------------------------------------ Tier1：LLM
    def build_prompt(self, text):
        style_lines = "\n".join("- %s：%s" % (k, v[0])
                                for k, v in STYLE_REGISTRY.items())
        face_lines = "\n".join("- %s：%s" % (k, FACE_LABEL[k]) for k in FACE_NAMES)
        system = (
            "你是「小星」这个虚拟人的性格调教解析器。用户会用一段大白话"
            "告诉他该怎么说话、该是个什么样的人。你把这段话翻译成结构化指令。\n\n"
            "严格规则（违反任何一条，该条作废）：\n"
            "1. 只能指认，不能发明。每一项必须带 anchor：**从用户原文里逐字"
            "复制**的一段话（不超过 12 字），不许改写、不许拼接。\n"
            "2. 只认对「小星」说的话（你要/你得/以后/说话/回复/别/不要/少/多）。"
            "用户在说自己的事、说别人的事、提问、转述别人的话——都不算。\n"
            "3. 特质只能从这五维里选：O 开放 / C 尽责 / E 外向 / A 宜人 / N 神经质。"
            "delta 是增量，范围 -0.12 ~ +0.12。\n"
            "4. 行为面只能从这三个里选：\n%s\ndelta 范围 -0.25 ~ +0.25。\n"
            "5. 说话风格只能用这些 id（能找到就选 id，找不到就留空）：\n%s\n"
            "6. 价值观/是非判断（做人要诚实、不能骗人）不属于这里——"
            "那是三观信条的地盘，一律不输出。\n"
            "7. 每项给 conf（0~1 你到底有多确定这是用户的明确要求）。"
            "含糊的、试探性的、开玩笑的，conf 给低。\n"
            "8. 一句分句只能归一类。认领不了的分句放进 unparsed，不要硬猜。\n\n"
            "只输出 JSON，不要任何解释文字：\n"
            '{"traits":[{"trait":"E","delta":-0.08,"anchor":"说话短一点","conf":0.9}],'
            '"faces":[{"face":"talkativeness","delta":-0.1,"anchor":"说话短一点","conf":0.8}],'
            '"styles":[{"id":"brevity","text":"","anchor":"说话短一点","conf":0.9}],'
            '"unparsed":[{"text":"那句话","why":"没听出具体要改成什么样"}]}'
        )
        return system, text

    def _parse_llm(self, text, rest):
        system, user = self.build_prompt(text)
        raw = self.llm_chat(system, user) or ""
        data = _repair_json(raw)
        if not isinstance(data, dict):
            raise ValueError("not-an-object")
        items, gaps = [], []
        for c in (data.get("traits") or []):
            items.append(dict(kind="trait", trait=c.get("trait"),
                              delta=c.get("delta"), why=c.get("anchor"),
                              conf=c.get("conf")))
        for c in (data.get("faces") or []):
            items.append(dict(kind="face", face=c.get("face"),
                              delta=c.get("delta"), why=c.get("anchor"),
                              conf=c.get("conf")))
        for c in (data.get("styles") or []):
            sid = (c.get("id") or "").strip()
            items.append(dict(kind="style", id=sid,
                              text=(c.get("text") or "").strip()
                                   or STYLE_REGISTRY.get(sid, ("", ""))[0],
                              rule=STYLE_REGISTRY.get(sid, ("", ""))[0],
                              why=c.get("anchor"), conf=c.get("conf"),
                              verbatim=False))
        for c in (data.get("unparsed") or []):
            gaps.append((c.get("text") or "").strip())
        return items, [g for g in gaps if g]

    # ------------------------------------------------ Tier0：关键词
    def _parse_keyword(self, text):
        items, gaps = [], []
        for clause in _clauses(text):
            if not clause:
                continue
            hit = False
            # 信条 / 风格 / 特质 / 行为面：优先级从「越具体」到「越抽象」
            for entry in TUNE_LEXICON:
                kind, target, pos, neg = entry
                d = _polarity(clause, pos, neg)
                if d == 0:
                    continue
                hit = True
                if kind == "trait":
                    cap = config.TUNE_MAX_DELTA
                    items.append(dict(kind="trait", trait=target,
                                      delta=_clip(d * _amplitude(clause), -cap, cap),
                                      why=clause, conf=0.8))
                else:
                    cap = config.TUNE_MAX_FACE
                    items.append(dict(kind="face", face=target,
                                      delta=_clip(d * _amplitude(clause), -cap, cap),
                                      why=clause, conf=0.8))
                break
            if hit:
                continue
            for sid, (rule, pat) in STYLE_REGISTRY.items():
                if re.search(pat, clause):
                    items.append(dict(kind="style", id=sid, text=rule, rule=rule,
                                      why=clause, conf=0.7, verbatim=True))
                    hit = True
                    break
            if not hit:
                gaps.append(clause)
        return items, gaps

    # ------------------------------------------------ G6：信条让位
    def _take_creed(self, text, draft):
        """信条先挑走「怎么判断」那一类，剩下的才归反应层。

        借 creed.detect 的六道守卫（问句/自誓/时间词/数字/事实层/收回词），
        子句级扫描——这一步是「两条账不混」的落地。
        """
        if self.store is None:
            return None
        try:
            from .creed import CreedBook, detect as creed_detect
        except ImportError:
            return None
        spans = []
        for clause in _clauses(text):
            if not clause:
                continue
            try:
                hit = creed_detect(clause)
            except Exception:                    # noqa: BLE001
                hit = None
            if hit is None:
                continue
            if _norm_key(hit["creed_text"]) in {_norm_key(c["text"])
                                               for c in draft["creeds"]}:
                continue
            draft["creeds"].append(dict(text=hit["creed_text"], why=clause))
            spans.append(clause)
        return dict(spans=spans) if spans else None

    # ------------------------------------------------ G1~G5：逐项过闸
    def _split_items(self, items, draft):
        for it in items:
            kind = it.get("kind")
            anchor = it.get("why") or ""
            # G1 锚定
            if not _anchored(anchor, draft["echo"]) and not _anchored(anchor, anchor):
                continue
            if not anchor.strip():
                continue
            # G2 定向（关键词路已经按分句判过，这里主要拦 LLM 的越界）
            if not _directed(anchor):
                continue
            if kind == "trait":
                name = (it.get("trait") or "").strip().upper()
                if name not in TRAIT_NAMES:            # G3
                    continue
                try:
                    delta = float(it.get("delta") or 0.0)
                except (TypeError, ValueError):
                    continue
                if abs(delta) < 1e-9:
                    continue
                if float(it.get("conf") or 0.0) < config.TUNE_MIN_CONF:   # G5
                    continue
                cap = config.TUNE_MAX_DELTA
                delta = _clip(delta, -cap, cap)
                if len(draft["traits"]) >= config.TUNE_MAX_TRAITS:
                    continue
                draft["traits"].append(dict(trait=name, delta=round(delta, 3),
                                           why=anchor, conf=round(float(it["conf"]), 2),
                                           effective="next-consolidation"))
            elif kind == "face":
                name = (it.get("face") or "").strip()
                if name not in FACE_NAMES:             # G3
                    continue
                try:
                    delta = float(it.get("delta") or 0.0)
                except (TypeError, ValueError):
                    continue
                if abs(delta) < 1e-9:
                    continue
                if float(it.get("conf") or 0.0) < config.TUNE_MIN_CONF:
                    continue
                cap = config.TUNE_MAX_FACE
                delta = _clip(delta, -cap, cap)
                if len(draft["faces"]) >= config.TUNE_MAX_FACES:
                    continue
                draft["faces"].append(dict(face=name, delta=round(delta, 3),
                                          why=anchor, conf=round(float(it["conf"]), 2),
                                          effect="prompt-only"))
            elif kind == "style":
                if float(it.get("conf") or 0.0) < config.TUNE_MIN_CONF_STYLE:
                    continue
                txt = _clean(it.get("text") or "", config.TUNE_STYLE_MAX_TEXT)
                if not txt:
                    continue
                if len(draft["styles"]) >= config.TUNE_MAX_STYLES:
                    continue
                draft["styles"].append(dict(
                    id=(it.get("id") or "").strip() or "custom", text=txt,
                    rule=_clean(it.get("rule") or txt, 80), why=anchor,
                    verbatim=bool(it.get("verbatim")),
                    effective="next-reply"))

    # ------------------------------------------------ 去重
    def _dedupe(self, draft):
        """已在账上的条目标 duplicate（不重复记，也不偷偷加权重）。

        加权重要走信条 reteach 那种「用户明说」的语义，不能靠重复提交。
        """
        if self.book is None:
            return
        existing = {_norm_key(s) for s in self.book.styles()}
        for s in draft["styles"]:
            if _norm_key(s["text"]) in existing:
                s["duplicate"] = True
                draft["duplicates"].append(dict(kind="style", text=s["text"]))
        # 同一 target 的特质条目：同句再说一遍 → 也算 duplicate 提示
        cur = self.book.trait_sum()
        for t in draft["traits"]:
            prev = cur.get(t["trait"], 0.0)
            if prev and (prev > 0) == (t["delta"] > 0) and abs(
                    abs(prev) - abs(t["delta"])) < 0.02:
                t["duplicate"] = True
                draft["duplicates"].append(
                    dict(kind="trait", text="%s %+.2f" % (
                        TRAIT_LABEL.get(t["trait"], t["trait"]), t["delta"])))


def _repair_json(raw):
    """从模型回包里抠出 JSON 对象（照 dh/extract/llm.py 的 _repair_json）。"""
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        raise ValueError("no-json")
    return json.loads(m.group(0))


# ================================================ 草案缓存（两段式的第一段）
class DraftCache:
    """草案住进程内存：TTL 10 分钟、LRU 8 份。

    为什么不落库：账本记的是**事实**，草案不是事实。落库后用户放弃 →
    append-only 删不掉 → 永久垃圾行；而且解析失败/低置信的输入落库，会让
    directive_live() 的过滤条件多一个分支，读到的地方越多漏的概率越大。
    TTL 10 分钟的理由：草案里带用户原话（可能有私事）不该长期滞留；也要够
    「读一遍 → 想一下 → 点头」，长于 30 分钟则草案里的 delta 可能对应已经
    变了的性格基线，就不准了。
    """

    def __init__(self, ttl=None, cap=None):
        self.ttl = config.TUNE_DRAFT_TTL if ttl is None else float(ttl)
        self.cap = config.TUNE_DRAFT_MAX if cap is None else int(cap)
        self._d = {}          # id -> (expires_at, seq, payload)
        self._seq = 0
        import threading
        self._lock = threading.Lock()

    def put(self, payload):
        import time
        import uuid
        now = time.time()
        with self._lock:
            self._gc(now)
            did = uuid.uuid4().hex[:8]
            self._seq += 1
            self._d[did] = (now + self.ttl, self._seq, payload)
            while len(self._d) > self.cap:
                oldest = min(self._d.items(), key=lambda kv: kv[1][1])[0]
                self._d.pop(oldest, None)
            return did, now + self.ttl

    def take(self, did):
        """取出即弹出（草案一次性：天然防双击重复落地）。"""
        import time
        now = time.time()
        with self._lock:
            row = self._d.get(did)
            if row is None:
                return None, "no-such-draft"
            exp, _seq, payload = row
            self._d.pop(did, None)
            if exp <= now:
                return None, "draft-expired"
            return payload, None

    def peek(self, did):
        import time
        now = time.time()
        with self._lock:
            row = self._d.get(did)
            if row is None or row[0] <= now:
                return None
            return row[2]

    def _gc(self, now):
        for k in [k for k, v in self._d.items() if v[0] <= now]:
            self._d.pop(k, None)

    def __len__(self):
        return len(self._d)
