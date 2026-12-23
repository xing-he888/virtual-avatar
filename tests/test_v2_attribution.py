"""归因与关联否认，使用确定性向量及模拟模型，不访问网络。"""
import json
import os
import sys
import tempfile
from unittest.mock import Mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dh.memory_v2 import DynamicMemoryV2
from dh.memory_v2.attribution import parse, from_model


def edge(v, a, b, kind):
    return v.con.execute(
        "SELECT max(l.weight) FROM links l JOIN concepts a ON l.src_id='con:'||a.con_id "
        "JOIN concepts b ON l.dst_id='con:'||b.con_id WHERE a.name=? AND b.name=? "
        "AND l.valid_to IS NULL AND l.rel_type=?", (a, b, kind)).fetchone()[0]


def test_offline():
    for text in ("舒服多了主要是因为你陪我，不是因为画画。",
                 "我放松不是因为画画，而是因为你陪着我！",
                 "主要是因为你陪我，不是因为画画"):
        v = DynamicMemoryV2(prefer_bge=False)
        v.ingest_turn("画画让我放松", t=10)
        old = edge(v, "画画", "放松安全感", "assoc")
        eid = v.ingest_turn(text, t=11)["ep_id"]
        assert edge(v, "陪伴", "放松安全感", "causal") == 0.88, text
        assert edge(v, "放松安全感", "画画", "assoc") == old * 0.35
        assert edge(v, "陪伴", "画画", "assoc") is None
        v.llm_client = Mock()
        v.llm_client.chat.return_value = json.dumps(
            {"attribution": {"boost": ["你陪我", "舒服"], "weaken": ["画画", "舒服"]}})
        v._refine_episode_with_llm(eid, text, 11)
        assert edge(v, "画画", "放松安全感", "assoc") == old * 0.35
        v.close()


def test_denial():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "graph.db")
        v = DynamicMemoryV2(path, prefer_bge=False)
        v.ingest_turn("喝茶让我放松", t=10)
        assert edge(v, "喝茶", "放松安全感", "assoc")
        for s in ("喝茶和放松没关系吗？", "听说喝茶和放松无关", "喝茶跟放松并非无关",
                  "如果喝茶和放松没关系", "喝茶与放松不是没关系", "喝茶和放松可能没关系"):
            assert parse(s) is None, s
            v.ingest_turn(s, t=11)
            assert edge(v, "喝茶", "放松安全感", "diff") is None
        v.ingest_turn("喝茶和放松没关系。", t=12)
        v.close()
        v = DynamicMemoryV2(path, prefer_bge=False)
        v.ingest_turn("喝茶，放松", t=13)
        for a, b in (("喝茶", "放松安全感"), ("放松安全感", "喝茶")):
            assert edge(v, a, b, "assoc") is None
            assert edge(v, a, b, "diff") == 0.90
        v.ingest_turn("我放松主要是因为喝茶，不是因为画画", t=14)
        assert edge(v, "喝茶", "放松安全感", "causal")
        assert edge(v, "喝茶", "放松安全感", "diff") is None
        v.ingest_turn("加班与失眠无关", t=15)
        assert edge(v, "加班", "失眠", "diff")
        v.close()


def test_model():
    text = "我舒服多了，多亏你陪我，而不是画画。"
    valid = {"boost": ["你陪我", "舒服"], "weaken": ["画画", "舒服"]}
    for bad in (None, [], {"boost": "舒服"}, dict(valid, weaken=["看书", "舒服"]),
                dict(valid, weaken=["画画", "我"]),
                {"boost": valid["weaken"], "weaken": valid["boost"]}):
        assert from_model(text, bad) is None
    assert from_model("如果" + text, valid) is None
    assert from_model(text, {"boost": ["舒服", "你陪我"], "weaken": ["画画", "你陪我"]}) is None
    for late in (False, True):
        v = DynamicMemoryV2(prefer_bge=False, llm_client=Mock())
        v.llm_client.chat.return_value = json.dumps({
            "concepts": [{"name": "舒服", "kind": "state"}, {"name": "你陪我"}],
            "attribution": valid})
        v.ingest_turn("画画让我放松", t=10)
        eid = v.ingest_turn(text, t=20)["ep_id"]
        if late:
            v.ingest_turn("陪伴跟放松无关", t=21)
        v._refine_episode_with_llm(eid, text, 20)
        assert bool(edge(v, "陪伴", "放松安全感", "causal")) != late
        assert bool(edge(v, "陪伴", "放松安全感", "diff")) == late
        v.close()


def test_background():
    v = DynamicMemoryV2(prefer_bge=False, llm_client=Mock())
    v.llm_client.chat.return_value = json.dumps({
        "attribution": {"boost": ["陪伴", "放松"], "weaken": ["画画", "放松"]}})
    v.ingest_turn("画画让我放松", t=10)
    before = edge(v, "画画", "放松安全感", "assoc")
    v.start_async_refiner()
    try:
        text = "陪伴让我放松，而非画画"
        eid = v.ingest_turn(text, t=20)["ep_id"]
        v._refine_q.join()
        assert edge(v, "陪伴", "放松安全感", "causal") == 0.88
        v._refine_episode_with_llm(eid, text, 20)
        assert edge(v, "画画", "放松安全感", "assoc") == before * 0.35
    finally:
        v.stop_async_refiner()
        v.close()


def test_ambiguous():
    v = DynamicMemoryV2(prefer_bge=False)
    for t, msg in enumerate(("主要是因为读书，不是因为画画", "画画让我放松，也让我压力很大",
                             "主要是因为读书，不是因为画画", "我放松可能是因为读书，不是因为画画")):
        v.ingest_turn(msg, t=t+1)
    assert not v.con.execute("SELECT 1 FROM links WHERE rel_type='causal'").fetchone()
    v.close()


if __name__ == "__main__":
    for test in (test_offline, test_denial, test_model, test_background, test_ambiguous):
        test()
        print("PASS:", test.__name__)
