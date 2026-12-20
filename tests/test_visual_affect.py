"""本地视觉反应、习惯与恢复。临时库，不启动摄像头或请求模型。"""
import json
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.chat_service import ChatServer
from vision.affect import observe, KEY, RECOVERY_SECONDS
from dh.llm_bridge import apply_appraisal


with tempfile.TemporaryDirectory() as tmp:
    app = ChatServer(store_path=str(Path(tmp) / "local.db"), idle_seconds=0)
    dh = app.dh
    try:
        with dh.store.lock:
            assert observe(dh, {}, 0) is None
            new = observe(dh, ["人"], 1)
            assert new.desirability == 0
            assert observe(dh, ["人"], 2) is None
            assert observe(dh, ["人", "猫"], 3) is not None
            assert observe(dh, ["猫", "人"], 4) is None
            assert observe(dh, ["狗"], 5, evaluate=False) is None
            assert observe(dh, ["狗"], 6) is None
            partial = observe(dh, ["人"], 904)
            full = observe(dh, ["人"], 904 + RECOVERY_SECONDS)
            assert 0 < partial.goal_relevance < full.goal_relevance == new.goal_relevance
            with patch.object(dh.growth.traits, "get", return_value={"O": -1, "E": -1}):
                quiet = observe(dh, ["人"], 5000)
                assert quiet.goal_relevance < full.goal_relevance
            before = dh.affect.state
            apply_appraisal(dh, full, "", visual=True)
            dh.save_affect()
            dh.store.commit()
            saved = json.loads(dh.store.get_meta("affect_state"))
            assert saved["a"] > before.a and saved["p"] == before.p
            assert saved["d"] == before.d
            assert json.loads(dh.store.get_meta(KEY))["人"] == 5000
            for gap in (1, RECOVERY_SECONDS):
                samples = []
                for i in range(100):
                    start = perf_counter_ns()
                    apr = observe(dh, ["人", "杯子"], 10000 + gap * i)
                    if apr is not None:
                        apply_appraisal(dh, apr, "", visual=True)
                        dh.save_affect()
                    samples.append((perf_counter_ns() - start) / 1e6)
                print("间隔", gap, "秒，评价耗时中位数 %.3f ms" % median(samples))
    finally:
        app.stop()
