"""Memory v2 撤回回归。临时库，禁用外部模型调用。"""
import os
import sys
import tempfile
from unittest.mock import Mock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dh.memory_v2 import DynamicMemoryV2
from web.chat_service import ChatServer


def test_graph_retraction():
    v = DynamicMemoryV2(prefer_bge=False)
    text = "小时候喜欢下雨，奶奶在窗边给我画画。"
    try:
        first = v.ingest_turn(text, t=10)["ep_id"]
        second = v.ingest_turn(text, t=90000)["ep_id"]
        v.sleep_consolidate(t=90001)
        node = f"ep:{first}"
        edges = v._edges(node)
        assert edges
        for edge in edges:
            v._edges(edge["dst"])
        version = v.graph_version()
        assert v.retract_by_text(" ", 90002) == 0
        assert v.retract_by_text(text, 90002, source_t=10) == 1
        assert v.graph_version() == version + 1
        assert v.retract_by_text(text, 90003, source_t=10) == 0
        assert v.graph_version() == version + 1
        assert not any(e["pol"] > 0 for e in v._edges(node))
        for edge in edges:
            assert not any(e["dst"] == node and e["pol"] > 0 for e in v._edges(edge["dst"]))
        assert [tuple(r) for r in v.con.execute(
            "SELECT status,truth_conf FROM episodes ORDER BY ep_id"
        )] == [("corrected", 0.08), ("active", 0.92)]
        assert v.con.execute("SELECT count(*) FROM turns").fetchone()[0] == 2
        v.llm_client = Mock()
        v.llm_client.chat.return_value = '{"concepts":[{"name":"延迟精修"}]}'
        v._refine_episode_with_llm(first, text, 10)
        assert not v._edges(node)
        v.sleep_consolidate(t=90004)
        result = v.recall(text, t=90005)
        assert [e["ep_id"] for e in result["episodes"]] == [second]
        assert not result["schemas"]
        assert v.retract_by_text("奶奶在窗边", 90006) == 1
        v.ingest_turn("今天去看海了", t=90007)
        assert not v._edges(f"ep:{second}")
    finally:
        v.close()


def test_web_retraction():
    with tempfile.TemporaryDirectory() as tmp:
        app = ChatServer(store_path=os.path.join(tmp, "chat.db"), idle_seconds=0)
        dh = app.dh

        def status(text):
            return dh.memory_v2.con.execute(
                "SELECT status FROM episodes WHERE instr(summary,?) ORDER BY ep_id DESC LIMIT 1",
                (text,)).fetchone()[0]

        try:
            with patch.object(app.llm, "configured", return_value=False):
                old = dh.hear("老王的电话是13800138000。")["written"][0]
                assert app.correct(old, value="")["error"] == "empty-value"
                assert status("13800138000") == "active"
                assert app.correct(old, value="13900139000")["ok"]
                assert status("13800138000") == "corrected"

                dh.ex.learn_alias("小李", "小李")
                old = dh.hear("小李的电话是13600136000。")["written"][0]
                app.last_cited = [old]
                app.on_chat("不对，是13700137000")
                assert status("13600136000") == "corrected"
                assert status("13700137000") == "active"
                new = dh.store.con.execute(
                    "SELECT fact_id FROM fact WHERE status='active' AND value='13700137000'"
                ).fetchone()[0]
                assert app.forget(new)["ok"]
                assert not app.forget(new)["ok"]
                assert status("13700137000") == "corrected"

                note = "黄昏时桥边飘着一只纸船"
                dh.hear(note)
                app.on_chat("那句话不算数")
                assert status(note) == "corrected"
                assert status("那句话不算数") == "corrected"

                # 第二阶段由模型指认引文，原话与当前指令都含引文。
                import time
                quote = "湖畔的风筝挂在树上"
                dh.hear(quote)
                command = f"我说的{quote}那句话作废"
                t = time.time()
                oid = dh.hear(command, t=t, correction=True)["obs_ids"][0]
                with patch.object(app.llm, "chat", return_value='{"retract_quote":"湖畔的风筝"}'):
                    result = app._retraction_finish(command, {"obs_id": oid}, t)
                assert result["out"]["grounded"]
                assert status(command) == "active"
                assert dh.memory_v2.con.execute(
                    "SELECT status FROM episodes WHERE summary=?", (quote,)
                ).fetchone()[0] == "corrected"
        finally:
            app.stop()


if __name__ == "__main__":
    test_graph_retraction()
    print("PASS: graph retraction")
    test_web_retraction()
    print("PASS: web retraction")
