"""外界刺激只计一次。临时库、模拟模型，无网络或摄像头调用。"""
import sys
from concurrent.futures import ThreadPoolExecutor
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from web.chat_service import ChatServer
from dh.llm_bridge import apply_appraisal, parse_appraisal

with tempfile.TemporaryDirectory() as tmp:
    app = ChatServer(store_path=str(Path(tmp) / "test.db"), idle_seconds=0)
    dh = app.dh
    try:
        assert not dh.hear("听你这么说我也很难过", speaker="小星")["valence_sourced"]
        assert dh.hear("我很难过")["valence_sourced"] < 0
        _, neutral = parse_appraisal('<appraisal>{"desirability":0}</appraisal>')
        assert neutral and apply_appraisal(dh, neutral, "你好") is None
        _, surprise = parse_appraisal('<appraisal>{"desirability":0,"novelty":0.9}</appraisal>')
        assert apply_appraisal(dh, surprise, "咦").a > 0

        with patch.object(app.llm, "configured", return_value=True), \
             patch.object(app, "_late_extract"), \
             patch.object(app, "_see_image", return_value=("test.jpg", "桌上的奖杯", None)), \
             patch.object(app.llm, "chat") as assess, \
             patch.object(app, "_run_voice_agent") as agent:
            assess.return_value = ('<appraisal>{"desirability":0.7,'
                                  '"novelty":0.5,"goal_relevance":0.8}</appraisal>')
            def respond(messages):
                assert "桌上的奖杯" in assess.call_args.args[1]
                assert "【当前状态】" in messages[0]["content"]
                assert dh.store.con.execute(
                    "SELECT count(*) FROM obs WHERE channel='appraisal'").fetchone()[0] == 2
                return '真替你开心！<appraisal>{"desirability":-1}</appraisal>', []

            agent.side_effect = respond
            result = app.on_chat("老王现在电话是多少？", image="mock")
            assert "桌上的奖杯" in agent.call_args.args[0][0]["content"]
            assert result["reaction"]["p"] > 0 and result["reaction"]["a"] > 0
            assert result["text"] == "真替你开心！"
            assert dh.store.con.execute(
                "SELECT count(*) FROM obs WHERE channel='appraisal'").fetchone()[0] == 2
            print("模拟视觉反馈", result["reaction"])
            with patch("vision.look.describe_image", return_value="花瓶摔碎了"), \
                 ThreadPoolExecutor(max_workers=1) as pool:
                assess.return_value = '<appraisal>{"desirability":-0.7}</appraisal>'
                before = dh.affect.state.p
                result = pool.submit(app._look_camera, "看看桌面")
                req = app.camera_poll(2)
                app.camera_frame(req["id"], "data:image/jpeg;base64,/9j/")
                assert "看过画面后的最新状态" in result.result()
                assert dh.affect.state.p < before
                print("摄像头工具返回前已更新情绪")
    finally:
        app.stop()
