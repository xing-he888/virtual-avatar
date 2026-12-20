"""用户原话的可撤回关联。只补充聊天上下文，不进入事实点查。"""
import math
import re

DAY = 86400
HALF_LIFE = 90 * DAY
TOPIC = r"[一-龥A-Za-z0-9]{2,16}"
PREFERENCE = re.compile(rf"(我朋友|我的朋友|我)(不喜欢|喜欢|讨厌)({TOPIC})")
OPINION = re.compile(rf"(?:我觉得|我认为)?({TOPIC})(不好|很好)")
RISK = re.compile(rf"(?:我觉得|我认为)?({TOPIC}?)容易({TOPIC})")
HABIT = re.compile(rf"(?:每当|每次)?({TOPIC}?)(?:的时候|时|天)?我(?:总是|经常|常常|习惯|会|都|在|喜欢)({TOPIC})")
UNSURE = re.compile(r"如果|假如|可能|也许|据说|听说|他说|她说|是否|什么|哪个|怎么|为什么|吗|呢|那个|这个|以前|曾经|[?？]")


def normalize(text):
    return re.sub("下雨天|(?<![暴雷大小阴梅])雨天", "下雨", text)


def parse(text):
    """整句匹配，避免把引语、部分条件和疑问当成断言。"""
    s = text.strip().rstrip("。！!.")
    if UNSURE.search(s) or re.search(r"说我|问我|不是|并非|好像|难道|似乎|还是|不一定|并不|要是|假设|会不会|是不是", s):
        return []
    parts = re.split(r"[，,]只是(?:我)?", s.removeprefix("其实"))
    if len(parts) == 2 and parts[1].startswith("不喜欢"):
        parts[1] = "我" + parts[1]
    links = []
    for part in parts:
        person = "用户"
        if m := PREFERENCE.fullmatch(part):
            who, value, topic = m.groups()
            person = "用户" if who == "我" else "用户的朋友"
            kind = "偏好"
        elif m := RISK.fullmatch(part):
            topic, value = m.groups()
            kind = "风险判断"
        elif m := OPINION.fullmatch(part):
            topic, value = m.groups()
            kind = "评价"
        elif m := HABIT.fullmatch(part):
            topic, value = m.groups()
            kind = "情境"
        else:
            return []
        if topic.startswith(("不", "我朋友", "我的朋友", "他", "她")) or "但是" in topic:
            return []
        links.append((person, normalize(topic), kind, value))
    return links


def record(con, obs_id, text):
    con.executemany(
        "INSERT OR IGNORE INTO memory_link(obs_id,person,topic,kind,value) VALUES(?,?,?,?,?)",
        [(obs_id, *link) for link in parse(text)])


def withdraw(con, obs_id):
    rows = con.execute("SELECT person,topic FROM memory_link WHERE obs_id=? AND revoked=0",
                       (obs_id,)).fetchall()
    if rows:
        con.execute("UPDATE memory_link SET revoked=1 WHERE obs_id=?", (obs_id,))
    return [dict(entity=p, predicate="关联." + topic, value=topic, obs_id=obs_id)
            for p, topic in rows]


def recall(con, question, now):
    """按人物、主题找一跳关联。每个主题的相反偏好从最近一次改口重新计数。"""
    q = normalize(question)
    focus = None
    if re.search("喜欢|讨厌|偏好", q) and "谁" not in q:
        if "我朋友" in q or "我的朋友" in q:
            focus = "用户的朋友"
        elif "我" in q:
            focus = "用户"
    broad = focus if re.search("什么|哪些|哪种", q) else None
    rows = con.execute("""
        SELECT l.*,o.t,o.payload FROM memory_link l JOIN obs o USING(obs_id)
        WHERE o.t<=? AND (instr(?,l.topic)>0 OR
          (l.kind IN ('情境','风险判断') AND (instr(?,l.value)>0 OR
           (length(?)>=2 AND instr(l.value,?)>0))) OR
          (? IS NOT NULL AND l.kind='偏好' AND l.person=?))
        ORDER BY o.t DESC,l.obs_id DESC
    """, (now, q, q, q, q, broad, broad)).fetchall()
    # 有明确主题时，不混入同一人的其他偏好。
    specific = any(r["topic"] in q for r in rows)
    groups = {}
    stopped = set()
    hidden = set()
    for r in rows:
        person, topic, kind, value = (r[x] for x in ("person", "topic", "kind", "value"))
        slot = (person, topic, kind, value if kind in ("风险判断", "情境") else "")
        if specific and topic not in q and value not in q:
            continue
        if (r["revoked"] or slot in stopped or
                (slot in groups and groups[slot]["value"] != value)):
            hidden.add(r["obs_id"])
            stopped.add(slot)
            continue
        if focus and person != focus:
            hidden.add(r["obs_id"])
            continue
        if slot not in groups:
            groups[slot] = dict(r, strength=0., count=0, last=None)
        link = groups[slot]
        # 同一轮反复提及不增加强度。回放和检索不写回。
        if link["last"] is None or link["last"] - r["t"] >= 1800:
            link["last"] = r["t"]
            link["count"] += 1
            evidence = .45 * math.pow(2, -(now - r["t"]) / HALF_LIFE)
            link["strength"] += (1 - link["strength"]) * evidence
    asks_risk = any(word in q for word in ("注意", "风险", "危险", "安全", "容易"))

    def rank(link):
        specificity = len(link["topic"]) if link["topic"] in q else 0
        return (link["kind"] == "偏好" and bool(focus), specificity,
                link["kind"] == "风险判断" and asks_risk,
                link["strength"], link["t"])

    ranked = sorted(groups.values(), key=rank, reverse=True)
    return [x for x in ranked if x["strength"] >= .05 and x["payload"] != question][:4], hidden
