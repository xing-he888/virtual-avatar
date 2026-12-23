"""记忆海只读快照，供 HTTP 与命令行共用。"""
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from .engine import DynamicMemoryV2

# 仅用于旧对话的视觉分组，不写回记忆或推断因果。
THEMES = {
    "初次相识": ("自我介绍", "介绍自己", "介绍一下你"),
    "声音": ("语音", "声音", "音色", "听听", "唱歌"),
    "眼前的世界": ("摄像头", "看见", "看到", "图片", "照片"),
    "心情": ("心情", "开心", "难过", "情绪", "高兴", "生气"),
    "往事": ("记得", "记忆", "忘记", "想起", "回忆"),
    "问候": ("你好", "早安", "晚上好", "在吗", "晚安"),
    "彼此的称呼": ("主人", "主任", "叫我", "称呼", "名字"),
}


def read_db(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=2)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    return db


def build(db_path, v2_path=None, now=None):
    now = time.time() if now is None else now
    path = Path(db_path)
    v2_path = Path(v2_path) if v2_path else path.with_name(path.stem + "_v2.db")
    nodes, edges, origins = {}, [], {}

    def add(key, kind, label, **fields):
        nodes[key] = dict(id=key, kind=kind, label=label, **fields)

    def link(a, b, rel, polarity=1, weight=None, context=""):
        if a in nodes and b in nodes:
            edges.append(dict(source=a, target=b, rel=rel, polarity=polarity,
                              weight=weight, context=context))

    with closing(read_db(path)) as main:
        hidden = {r[0] for r in main.execute(
            "SELECT obs_id FROM memory_link WHERE revoked=1 UNION "
            "SELECT src_obs FROM fact WHERE status IN ('retracted','rejected','superseded')")}
        history = {(r["t"], r["payload"]): r for r in main.execute(
            "SELECT obs_id,t,payload,valence FROM obs WHERE source IN ('用户','我') "
            "AND kind='told' AND channel IN ('text','voice') ORDER BY t DESC LIMIT 2000")}
        facts = main.execute("SELECT * FROM fact WHERE status='active'").fetchall()
    if v2_path.is_file():
        with closing(read_db(v2_path)) as v:
            # 所有 v2 原话都从旧层排除，尤其是已更正和敏感情景。
            turns = {}
            for r in v.execute("SELECT turn_id,t,text FROM turns"):
                old = history.pop((r["t"], r["text"]), None)
                turns[r["turn_id"]] = (r["text"], old["obs_id"] if old else None)
            for r in v.execute("SELECT * FROM episodes WHERE status='active' ORDER BY t_end DESC LIMIT 2000"):
                source = [turns[i] for i in json.loads(r["source_turn_ids"]) if i in turns]
                if any(oid in hidden for _, oid in source):
                    continue
                key = f"ep:{r['ep_id']}"
                add(key, "episode", r["summary"][:18], text=r["summary"], t=r["t_end"],
                    quotes=[s for s, _ in source], context=r["context_tag"], valence=r["valence"],
                    truth=r["truth_conf"], stability=r["stability"],
                    recall=DynamicMemoryV2.retrievability(r, now))
                for _, oid in source:
                    if oid is not None:
                        origins[oid] = key
            links = v.execute("SELECT src_id,dst_id,rel_type,polarity,weight,context_tag "
                              "FROM links WHERE valid_to IS NULL AND weight>=0.05 ORDER BY weight DESC").fetchall()
            visible = {b for a, b, *_ in links if a in nodes and b.startswith("con:")}
            concepts = {}
            for r in v.execute("SELECT con_id,name,kind FROM concepts"):
                key = f"con:{r['con_id']}"
                if key in visible:
                    concepts[r["name"]] = key
                    add(key, "concept", r["name"], category=r["kind"])
            for row in links:
                link(*row)
            for r in v.execute("SELECT * FROM schemas WHERE valid_to IS NULL"):
                evidence = [(f"ep:{i}", sign) for col, sign in
                            (("support_ep_ids", 1), ("counter_ep_ids", -1)) for i in json.loads(r[col])]
                if any(k not in nodes for k, _ in evidence):
                    continue
                key = f"schema:{r['schema_id']}"
                add(key, "schema", r["topic"], text=r["summary"], truth=r["confidence"], t=r["updated_t"])
                link(key, concepts.get(r["topic"]), "topic")
                for k, sign in evidence:
                    link(key, k, "support" if sign > 0 else "counter", sign)
    for (_, text), r in history.items():
        if r["obs_id"] in hidden or not text:
            continue
        key = f"obs:{r['obs_id']}"
        origins[r["obs_id"]] = key
        add(key, "episode", text[:18], text=text, t=r["t"], valence=r["valence"], legacy=True)
        for label, cues in THEMES.items():
            if any(w in text for w in cues):
                topic = "archive:" + label
                add(topic, "concept", label, legacy=True)
                link(key, topic, "archive")
    for r in facts:
        key = f"fact:{r['fact_id']}"
        pred = r["predicate"].removeprefix("关系.")
        add(key, "fact", pred, text=f"{r['entity']} · {pred} · {r['value']}",
            truth=r["conf"], t=r["valid_from"])
        link(key, origins.get(r["src_obs"]), "source")
    return dict(meta=dict(version=2, built_at=now), nodes=list(nodes.values()), edges=edges)
