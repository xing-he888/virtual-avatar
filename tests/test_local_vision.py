"""离线执行 .venv/bin/python tests/test_local_vision.py"""
import base64
import importlib.util
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision import local
from web.chat_service import ChatServer

for q in ("有没有杯子", "手机在哪里", "画面中有人吗", "帮我看看镜头前有没有猫？"):
    assert local.capability(q), q
# 分开判断数量、支撑关系、动作、内容物和持有关系，避免只匹配名词。
for q in ("画面里有几个人？", "桌上有杯子吗？它在画面的左边还是右边？",
          "这个人是不是正在用手机拍照？", "杯子里装的是咖啡还是茶？",
          "手机是不是被这个人拿在手里？", "杯子上写了什么", "我手里有没有手机", "那个人是谁", "手机在哪里，有几部", "有没有红色杯子"):
    assert not local.capability(q), q

def response(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


hit = [(.91, .2, .5)]
with patch.object(local, 'WEIGHTS', Path(__file__)), patch.object(local, 'detect') as detect:
    center = [(.9, .5, .5)]
    detect.side_effect = [{"手机": boxes} for boxes in (center, center, hit, hit)]
    assert "中间" in local.inspect_scene("画面中间有没有手机？", "first", "last")[0]
    assert local.inspect_scene("画面中间有没有手机？", "first", "last")[0] is None
    for uncertain in ([], [(.4, .2, .5)], [(.9, .8, .5)], hit + [(.5, .7, .5)]):
        detect.side_effect = [{"杯子": hit}, {"杯子": uncertain}]
        assert local.inspect_scene("杯子在哪里", "first", "last")[0] is None
    detect.side_effect = [{"杯子": hit}] * 3
    assert "左侧" in local.inspect_scene("杯子在哪里", "first", "last")[0]
    assert local.inspect_scene("杯子在哪里", None, "last")[0] is None

with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(1) as pool:
    app = ChatServer(store_path=str(Path(tmp) / "test.db"), idle_seconds=0)
    def ask(q, frame, pair):
        future = pool.submit(app._look_camera, q)
        req = app.camera_poll(2)
        assert req["pair"] == pair
        app.camera_frame(req["id"], frame, previous=frame if pair else None)
        return future.result(timeout=8)

    try:
        with patch.object(app.llm, "chat_raw", return_value=response('{"need_image":true}')), \
             patch("vision.look.describe_image", return_value="远程结果") as remote, \
             patch.object(app.llm, "configured", return_value=True), \
             patch.object(app, "_assess_event", return_value=None) as assess:
            def impulses():
                return app.dh.store.con.execute(
                    "SELECT count(*) FROM obs WHERE channel='visual_appraisal'").fetchone()[0]
            if local.WEIGHTS.is_file() and importlib.util.find_spec("matplotlib"):
                import matplotlib
                photo = Path(matplotlib.get_data_path()) / "sample_data/grace_hopper.jpg"
                uri = "data:image/jpeg;base64," + base64.b64encode(photo.read_bytes()).decode()
                before = app.dh.affect.state.a
                assert "看到了人" in ask("画面里有人吗", uri, True)
                assert app.dh.affect.state.a > before and impulses() == 1
                assert "看到了人" in ask("画面里有人吗", uri, True)
                assert impulses() == 1
                remote.assert_not_called()
                assess.assert_not_called()
                print("真实权重与样片通过，未调用远程视觉及情绪评价")
                assert ask("有没有猫", uri, True) == "远程结果"
                remote.assert_called_once()
                assert impulses() == 1
            else:
                print("跳过权重实测，未安装 YOLOX 或 matplotlib 样片")
            with patch.object(local, "WEIGHTS", Path(tmp) / "missing"):
                assert ask("有没有人", "data:image/jpeg;base64,/9j/", True) == "远程结果"
            assert ask("他在做什么", "data:image/jpeg;base64,/9j/", True) == "远程结果"
        with patch.object(app.llm, "configured", return_value=True), \
             patch.object(app, "_assess_event", return_value=None), \
             patch.object(app, "_late_extract"), \
             patch.object(local, "WEIGHTS", Path(__file__)), \
             patch.object(app.llm, "chat_raw", return_value=response('{"need_image":true}')) as judge, \
             patch.object(local, "detect", return_value={"人": hit}) as detector, \
             patch("vision.look.describe_image", return_value="远程结果") as remote:
            for q, label in [("你看看摄像头没有没有人", "本地识别"),
                             ("看看摄像头里有没有猫", "本地 → 文字模型 → 视觉大模型（缺少细节）")]:
                future = pool.submit(app.on_chat, q)
                req = app.camera_poll(3)
                app.camera_frame(req["id"], "data:image/jpeg;base64,/9j/", previous="data:image/jpeg;base64,/9j/")
                result = future.result(timeout=8)
                assert result["camera_route"].startswith(label), result
                assert app.history_data()["history"][-1]["camera_route"] == result["camera_route"]
                print(label)
            assert detector.call_count == 4
            remote.assert_called_once()
            assert ask("他在做什么", "data:image/jpeg;base64,/9j/", True) == "远程结果"
            assert detector.call_count == 6
            assert "能确认的有人" in ask("看看摄像头里有什么", "data:image/jpeg;base64,/9j/", True)
            assert remote.call_count == 2
            assert "本地初步检出人" in remote.call_args.kwargs["question"]
            judge.return_value = response('{"use":[1]}')
            assert "人在画面左侧" in ask("你看下你面前是什么", "data:image/jpeg;base64,/9j/", True)
            sent = str(judge.call_args.args[0])
            assert "人在画面左侧" in sent and "base64" not in sent
            for invalid in ('{"use":[2]}', '无结果', '{"need_image":1}', '{"use":[true]}'):
                judge.return_value = response(invalid)
                assert "只能确认" in ask("你瞅瞅前面是啥", "data:image/jpeg;base64,/9j/", True)
            # 完整工具链中即使模型改写了问题，也要以原话判断需要哪些信息。
            from web.tool_agent import ToolAgent
            from web.tools import ToolContext
            tool = SimpleNamespace(id="look1", function=SimpleNamespace(
                name="take_a_look", arguments='{"question":"详细描述外貌和背景"}'))
            first = response("")
            first.choices[0].message.tool_calls = [tool]
            judge.reset_mock()
            judge.side_effect = [first, response('{"use":[1]}')]
            agent = ToolAgent(app.llm, ToolContext(look_camera=app._look_camera))
            detector.return_value = {"人": hit, "杯子": hit}
            with patch.object(app, "_agent_app", return_value=agent):
                future = pool.submit(app.on_chat, "你看下你面前是什么")
                req = app.camera_poll(3)
                app.camera_frame(req["id"], "data:image/jpeg;base64,/9j/", previous="data:image/jpeg;base64,/9j/")
                result = future.result(timeout=8)
                assert result["camera_route"].startswith("本地 → 文字模型（未传图）"), result
                assert "视觉唤醒 +" in result["camera_route"]
                assert judge.call_count == 2
                assert result["text"] == "人在画面左侧。"
                assert "你看下你面前是什么" in str(judge.call_args.args)
                assert "人在画面左侧" in str(judge.call_args.args)
            prior = impulses()
            judge.side_effect = TimeoutError()
            assert "只能确认" in ask("谁在镜头前", "data:image/jpeg;base64,/9j/", True)
            assert remote.call_count == 2
            assert impulses() == prior
            detector.return_value = {"狗": hit}
            assert "只能确认" in ask("画面中有什么特征", "data:image/jpeg;base64,/9j/", True)
            assert impulses() == prior + 1
            assert remote.call_count == 2
        with patch.object(app.llm, "configured", return_value=True), \
             patch.object(app, "_assess_event", return_value=None), \
             patch.object(app, "_late_extract"), \
             patch.object(app, "_look_camera", return_value="画面中看到了人。") as camera, \
             patch.object(app, "_run_voice_agent", return_value=('<tool_call>{"name":"take_a_look","arguments":{}}</tool_call>', [])) as agent:
            q = "看看摄像头里有没有人？"
            assert "看到了人" in app.on_chat(q)["text"]
            camera.assert_called_once_with(q)
            agent.assert_not_called()
            assert "tool_call" not in app.on_chat("帮我看看今天的天气")["text"]
            agent.assert_called_once()
            camera.assert_called_once()
    finally:
        app.stop()
print("本地视觉分流通过")
