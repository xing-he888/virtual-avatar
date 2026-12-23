# -*- coding: utf-8 -*-
"""前额叶表达克制门控（沙盒版）：解决“每轮都机械联想”的问题。

核心原则（融合 Badre & Wagner 2007 / Koriat & Goldsmith 1996 / Codex 评审结论）：
1. 静默层隔离：silent_background 只输出抽象氛围/行为提示，绝不传入未放行事件的原文。
2. 确定性门控决定“能不能说”，主回复模型决定“要不要说”。
3. 双重冷却：同事件/同主题簇 24 小时冷却 + 全局主动联想至少间隔 6 轮，每轮最多放行 1 条。
4. 意图优先：用户明确追问往事或人物属性时，绕过主动联想冷却，准确作答。
5. 按实际说出记账：mark_spoken() 检查模型正文是否真的提及，放行但没说不浪费冷却。
"""
import re

DAY = 86400.0

_BAN_RE = re.compile(r"(?:别|不要|不许|禁止|别给我|不用|不准)\s*(?:再|老是|总是)?\s*(?:提|说起|聊起|谈起|翻旧账)|不想再?提")
_EXPLICIT_QUERY_RE = re.compile(
    r"还记得|记不记得|记得吗|^记得[？?]?$|忘了吗|(?:上次|之前|以前|那次|当时).{0,10}(?:说|提|聊|那个|那件|什么|谁|哪|吗|[?？])"
    r"|(?:小[\u4e00-\u9fff]|老[\u4e00-\u9fff]|[A-Za-z]{2,}|我|他|她|同事|同学|朋友|妈妈|爸爸|奶奶)"
    r".{0,6}(?:爱吃|喜欢|讨厌|住在?|电话|生日|是谁|叫什么|怎么样了|做什么工作).{0,15}(?:吗|呢|哪|什么|几|谁|多少|[?？])"
    r"|(?:你说过|我说过|来着[？?]?$|\bdo you remember\b)", re.I
)
_ATTRIBUTE_RE = re.compile(r"(?:爱吃|喜欢|讨厌|住哪|叫什么|生日|电话).*(?:吗|呢|哪|什么|几|多少|[?？])")
_ALIASES = (
    ("吃辣", "嗜辣", "无辣不欢", "辣的"), ("轮渡", "渡轮", "坐船"),
    ("画画", "绘画", "画图"), ("奶奶", "祖母"), ("高速", "高速公路"),
    ("暴雨", "大雨"), ("江边", "江畔"), ("猫粮", "猫食"),
)
_GENERIC = re.compile(r"今天|明天|昨天|最近|现在|以前|平时|一直|时候|觉得|其实|特别|非常|喜欢|讨厌|我们|你们|他们|真的|记得|知道|可以|一起|还是|就是|那个|这个|有点|好像|已经|什么|不要|想要|开心|压力|辛苦|好好|休息|没事|没关系|不想|上次|之前|[我你他她的了在是也都很和就会啊呀吧吗呢过]")
_ENGLISH = re.compile(r"[a-z]+(?:[-'][a-z]+)*", re.I)
_STOP = set("i you he she it we they the and that this was were are has have had for with like likes love loves remember really today yesterday".split())


def _mentioned(ep, reply, other=""):
    # 两条放行项共用的姓名或细节不能单独确定说出的是哪一条。
    summary = ep.get("summary", "")[:384]
    words = set(_ENGLISH.findall(summary.lower())) & set(_ENGLISH.findall(reply.lower()))
    words -= set(_ENGLISH.findall(other.lower()))
    if any(len(w) >= 3 and w not in _STOP and re.search(r"\b" + re.escape(w.title()) + r"\b", summary, re.ASCII)
           for w in words):
        return True
    if any(any(x in summary for x in group) and any(x in reply for x in group)
           and not any(x in other for x in group) for group in _ALIASES):
        return True
    names = re.findall(r"[小老阿][陈张王李赵刘周吴林杨黄徐孙马何郑朱胡郭]", summary)
    actors = ep.get("actors") or []
    if isinstance(actors, str):
        actors = actors.split(",")
    if any(len(x) >= 2 and x in summary and x in reply and x not in other for x in names + list(actors)):
        return True
    # 单个普通双字词不作为证据，要求连续细节或两个不重叠的线索。
    def chunks(text):
        return re.findall(r"[\u4e00-\u9fff]{2,}", _GENERIC.sub(" ", text))
    target = " ".join(chunks(reply))
    hits = words - _STOP - {w for w in words if len(w) < 4}
    for part in chunks(summary):
        i = 0
        while i + 1 < len(part):
            if len(part) >= i + 3 and part[i:i+3] in target and part[i:i+3] not in other:
                return True
            if part[i:i+2] in target and part[i:i+2] not in other:
                hits.add(part[i:i+2])
                i += 2
            else:
                i += 1
    return len(hits) >= 2


_SHORT_GREETING_RE = re.compile(
    r"^(嗯+|哦+|好+|行|好的|哈哈+|呵呵|早安|晚安|吃了没|在吗|没事|算了|随便)[。！!~～]*$"
)


class ExpressionGate:
    """管理记忆召回结果到对话 Prompt 之间的表达克制与冷却状态。"""

    def __init__(self, episode_cooldown_s=DAY, global_turn_gap=6, proactive_threshold=0.66, engine=None):
        self.engine = engine
        self._blocked = set()
        self._last_spoken = []
        self._activated = ()
        self.episode_cooldown_s = float(episode_cooldown_s)
        self.global_turn_gap = int(global_turn_gap)
        self.proactive_threshold = float(proactive_threshold)
        self.turn_index = 0
        self.last_proactive_turn = -999
        self.last_spoken_ep = {}       # ep_id -> t
        self.last_spoken_cluster = {}  # cluster_key -> t
        self._pending_offered = []     # 本轮放行给模型的候选，等回复后核对是否真的说出

    def _cluster_key(self, ep):
        return ep.get("context_tag") or f"ep:{ep['ep_id']}"

    def is_explicit_memory_query(self, query):
        s = (query or "").strip()
        if not s or _SHORT_GREETING_RE.match(s):
            return False
        return not _BAN_RE.search(s) and bool(_EXPLICIT_QUERY_RE.search(s))

    def mark_sensitive(self, ep_id):
        if self.engine is not None:
            self.engine.mark_sensitive(ep_id)
        self._blocked.add(ep_id)
        self._pending_offered = [(ep, flag) for ep, flag in self._pending_offered if ep["ep_id"] != ep_id]

    def filter(self, query, recall_out, t, mood_p=0.0):
        """把 recall_out 分流为 silent_hints（绝无原文）与 speakable（0-1条可提起，或明确追问结果）。"""
        self.turn_index += 1
        self._pending_offered = []
        s = (query or "").strip()
        candidates = recall_out.get("episodes") or []
        self._activated = recall_out.get("activated_ids", ())
        ban = _BAN_RE.search(s)
        if ban:
            target = s[ban.end():].strip("起了吧啊 。！？!?，,")
            target = re.sub(r"(?:那件事|这件事|的事|那事)$", "", target)
            if target in ("", "这个", "那个", "这事", "了"):
                ids = self._last_spoken
            else:
                ids = [ep["ep_id"] for ep in candidates
                       if len(target) >= 2 and target.casefold() in ep["summary"].casefold()]
            for eid in ids:
                self.mark_sensitive(eid)
            return dict(turn_index=self.turn_index, explicit_query=False, speakable=[],
                        silent_hints=["尊重用户的禁提要求，简短回应，不复述相关内容。"],
                        disambiguate_contexts=[], suppressed_reason="do_not_mention")

        episodes = [ep for ep in candidates if ep["ep_id"] not in self._blocked
                    and ep.get("status", "active") == "active" and not ep.get("sensitive")
                    and not ep.get("do_not_mention") and not ep.get("mood_repair_buffer")
                    and ep["truth_conf"] >= 0.3]
        explicit = self.is_explicit_memory_query(s) or bool(_ATTRIBUTE_RE.search(s) and any(
            name and name in s for ep in episodes for name in ep.get("actors", []) if len(name) >= 2))
        is_short = not explicit and (bool(_SHORT_GREETING_RE.match(s)) or len(s) <= 3)
        schemas = recall_out.get("schemas") or []
        contexts = {ep.get("context_tag") for ep in episodes}
        disambig = [ctx for ctx in recall_out.get("disambiguate_contexts") or [] if ctx in contexts][:3]
        if len(disambig) < 2:
            disambig = []

        # 1. 构建严格隔离的 silent_hints（只放抽象风格/氛围提示，绝不夹带任何事件原话！）
        silent_hints = []
        low = mood_p <= -0.35 or any(w in s for w in ("压力", "累", "烦", "崩", "不想干"))
        if low:
            silent_hints.append("用户此刻偏疲惫或低落，优先温柔共情、少说教少追问，不必刻意翻旧账。")
        if disambig:
            silent_hints.append("情境可能有歧义，必要时先自然地确认。")
        elif schemas:
            silent_hints.append("保持熟人般的自然分寸，不要生硬复述长期习惯。")

        if is_short:
            return {
                "turn_index": self.turn_index,
                "explicit_query": False,
                "silent_hints": silent_hints,
                "speakable": [],
                "disambiguate_contexts": [],
                "suppressed_reason": "short_greeting",
            }

        # 2. 明确追问往事/人物属性：绕过冷却，放行最相关 1-2 条（带说话人前缀防人称错位）
        if explicit:
            # 人名追问优先保留有对应实体的候选，避免第二条无关记忆进入提示。
            names = re.findall(r"[小老阿][陈张王李赵刘周吴林杨黄徐孙马何郑朱胡郭]|[A-Z][a-z]+", s)
            if names and _ATTRIBUTE_RE.search(s):
                episodes = [ep for ep in episodes if any(n.lower() in ep["summary"].lower() for n in names)]
            chosen = []
            for ep in episodes[:2]:
                chosen.append(self._format_speakable(ep, reason="explicit_query"))
            self._pending_offered = [(ep, False) for ep in episodes[:2]]
            return {
                "turn_index": self.turn_index,
                "explicit_query": True,
                "silent_hints": silent_hints,
                "speakable": chosen,
                "disambiguate_contexts": disambig,
                "suppressed_reason": None if chosen else "no_relevant_match",
            }

        # 3. 主动联想模式：受全局轮次冷却 + 单事件/簇 24h 冷却 + 表达突显阈值三重门控
        if (self.turn_index - self.last_proactive_turn) < self.global_turn_gap:
            return {
                "turn_index": self.turn_index,
                "explicit_query": False,
                "silent_hints": silent_hints,
                "speakable": [],
                "disambiguate_contexts": disambig,
                "suppressed_reason": "global_turn_cooldown",
            }

        cutoff = t - self.episode_cooldown_s
        if self.engine is not None:
            keys = {key for ep in episodes for key in (("ep", ep["ep_id"]), ("cluster", self._cluster_key(ep)))}
            cooling = self.engine.cooldowns(keys, cutoff)
        else:
            cooling = set()
            for kind, cache in (("ep", self.last_spoken_ep), ("cluster", self.last_spoken_cluster)):
                for key, stamp in list(cache.items()):
                    if stamp <= cutoff:
                        del cache[key]
                    else:
                        cooling.add((kind, key))
        best = None
        best_score = 0.0
        for ep in episodes:
            if ep["truth_conf"] < 0.55:
                continue
            eid = ep["ep_id"]
            ckey = self._cluster_key(ep)
            # 单事件与同情境簇 24h 冷却检查
            if ("ep", eid) in cooling or ("cluster", ckey) in cooling:
                continue

            # 表达突显分：0.40 相关性 + 0.35 当前帮助度 + 0.25 情境匹配度
            relevance = min(1.0, max(0.0, float(ep["score"])))
            if low:
                if (ep["effective_valence"] < -0.3 or relevance < 0.65
                        or not _mentioned(ep, s)
                        or not re.search("放松|安心|安全感|缓解|舒服|有用|有效|陪伴", ep["summary"])):
                    continue
                helpfulness = 0.60
            else:
                helpfulness = 0.72 if ep["graph_act"] > 0.35 else 0.45
            ctx_match = 0.90 if (recall_out.get("active_context") and recall_out["active_context"] == ep.get("context_tag")) else 0.65
            speak_score = 0.40 * relevance + 0.35 * helpfulness + 0.25 * ctx_match
            if speak_score > best_score:
                best_score = speak_score
                best = ep

        if best is not None and best_score >= self.proactive_threshold:
            self._pending_offered = [(best, True)]
            return {
                "turn_index": self.turn_index,
                "explicit_query": False,
                "silent_hints": silent_hints,
                "speakable": [self._format_speakable(best, reason="proactive_salient")],
                "disambiguate_contexts": disambig,
                "suppressed_reason": None,
                "speak_score": round(best_score, 3),
            }

        return {
            "turn_index": self.turn_index,
            "explicit_query": False,
            "silent_hints": silent_hints,
            "speakable": [],
            "disambiguate_contexts": disambig,
            "suppressed_reason": "below_threshold_or_cooldown",
            "speak_score": round(best_score, 3),
        }

    def _format_speakable(self, ep, reason):
        ctx = f"[{ep['context_tag'][:40]}]" if ep.get("context_tag") else ""
        return {
            "ep_id": ep["ep_id"],
            "cluster_key": self._cluster_key(ep),
            "reason": reason,
            "context_tag": ep.get("context_tag", ""),
            "text": f"用户曾说过{ctx}：{ep['summary'][:384]}",
        }

    def mark_spoken(self, reply_text, t):
        """生成后核对：只有模型正文中确实提及了该旧事，才记入冷却（放行未说不耗冷却）。"""
        reply = reply_text or ""
        pending, self._pending_offered = self._pending_offered, []
        hits = []
        for ep, proactive in pending:
            other = " ".join(x["summary"] for x, _ in pending if x["ep_id"] != ep["ep_id"])
            if _mentioned(ep, reply, other):
                hits.append((ep, proactive))
        clusters = {ep["ep_id"]: self._cluster_key(ep) for ep, _ in hits}
        if not clusters:
            return []
        if self.engine is not None:
            confirmed = self.engine.confirm_recall(clusters, t, self._activated, clusters)
        else:
            confirmed = set(clusters)
            for eid, key in clusters.items():
                self.last_spoken_ep[eid] = self.last_spoken_cluster[key] = float(t)
        if any(proactive and ep["ep_id"] in confirmed for ep, proactive in hits):
            self.last_proactive_turn = self.turn_index
        self._last_spoken = [eid for eid in clusters if eid in confirmed]
        return list(self._last_spoken)

    def format_prompt_block(self, gated):
        """组装克制、自然、不诱导复读的 Prompt 记忆段。"""
        lines = []
        if gated["silent_hints"]:
            lines.append("【当前对话分寸（仅内心参考，不要复述）】")
            for h in gated["silent_hints"]:
                lines.append(f"- {h}")
        if gated["speakable"]:
            if gated["explicit_query"]:
                lines.append("【相关记忆（供准确回答，注意区分人称：这是用户说过的话）】")
            else:
                lines.append("【可选顺口一提的旧事（仅在非常自然体贴时顺带一提，不提也完全可以）】")
            for sp in gated["speakable"]:
                lines.append(f"- {sp['text']}")
        return "\n".join(lines)[:1200]
