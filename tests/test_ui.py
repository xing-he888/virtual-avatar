# -*- coding: utf-8 -*-
"""前端 UI 控制层（/api/ui + 三个工具的白名单底座）的检验。
运行：.venv/bin/python tests/test_ui.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

PASS = 0


def ok(cond, name, extra=""):
    global PASS
    assert cond, "FAIL: %s %s" % (name, extra)
    PASS += 1
    print("  ✓ %s %s" % (name, extra))


tmp = tempfile.mkdtemp()
from web.chat_service import ChatServer                  # noqa: E402
app = ChatServer(store_path=os.path.join(tmp, "t.db"), idle_seconds=0)

# ---------------------------------------------------------------- 1 默认值
print("\n[1] 默认 UI 配置：预设解析成 CSS 变量")
cfg = app.ui_config()
ok(cfg["avatar_emoji"] == "🙂" and cfg["background"] == "deepspace", "出厂默认")
# 2026-11 二次改版契约（用户裁决：照 DeepSeek，纯白/纯黑）：每个预设是
# 一套完整 token 主题成套下发；默认「简白」对标 DeepSeek 浅色（白底+蓝
# 强调），「墨黑」对标深色；出厂头像色相为中性蓝 220。
ok(cfg["vars"]["--bg-a"] == "#FFFFFF" and cfg["vars"]["--accent"] == "#4D6BFE",
   "默认预设「简白」→ 纯白底 + DeepSeek 蓝",
   "%s / %s" % (cfg["vars"]["--bg-a"], cfg["vars"]["--accent"]))
ok(all(k in cfg["vars"] for k in ("--surface-top", "--bubble-user", "--text",
                                  "--dim", "--line", "--accent-ink", "--mask-bg")),
   "预设是完整主题（表面/气泡/文字/描边/遮罩成套）")
ok(cfg["avatar_hue"] == 220, "出厂头像光球色相 = 中性蓝 220")

# ---------------------------------------------------------------- 2 白名单
print("\n[2] 白名单校验：非法背景/超界数值被钳制或拒绝")
app.set_ui({"background": "my-custom-css"})              # 非法预设
ok(app.ui_config()["background"] == "deepspace", "非法预设名拒绝（LLM 注不进 CSS）")
app.set_ui({"avatar_hue": 999, "intensity": 7, "mood_glow": -3})
c = app.ui_config()
ok(c["avatar_hue"] == 360 and c["intensity"] == 1.0 and c["mood_glow"] == 0.0,
   "数值钳制 0-1 / 0-360", str((c["avatar_hue"], c["intensity"], c["mood_glow"])))
app.set_ui({"avatar_emoji": "✨✨✨✨✨✨✨✨✨九个字"})
ok(len(app.ui_config()["avatar_emoji"]) <= 8, "头像内容限长（防塞整段话）")
app.set_ui({"avatar_img": 5})
ok(app.ui_config()["avatar_img"] == 1, "avatar_img 收敛为开关（真值→1）")
app.set_ui({"avatar_img": 0})
ok(app.ui_config()["avatar_img"] == 0, "avatar_img 关→0（出厂默认 0=emoji）")

# ---------------------------------------------------------------- 3 真值持久
print("\n[3] 真值入库：重启（新实例同库）读到同一个人")
app.set_ui({"avatar_emoji": "🌙", "background": "neon"})
app2 = ChatServer(store_path=os.path.join(tmp, "t.db"), idle_seconds=0)
c2 = app2.ui_config()
ok(c2["avatar_emoji"] == "🌙" and c2["background"] == "neon",
   "UI 偏好跟库走（桌面/网页两客户端一致）")
ok("state" in dir(app) and app2.state()["ui"]["bg_name"] == "蔷薇",
   "/api/state 带 ui 段（前端轮询即得；neon 预设 2026-11 改版更名蔷薇）")
app2.shutdown()

# ---------------------------------------------------------------- 4 工具表
print("\n[4] LLM 工具表：三个 UI 工具已注册且 schema 收紧")
names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS]
for n in ("set_own_avatar", "set_chat_background", "set_presence"):
    ok(n in names, "工具已注册：%s" % n)
bg_tool = next(t for t in ChatServer.VOICE_TOOLS
               if t["function"]["name"] == "set_chat_background")
ok(bg_tool["function"]["parameters"]["properties"]["preset"]["enum"]
   == list(ChatServer.UI_BACKGROUNDS.keys()),
   "preset 是枚举（LLM 只能选白名单，不能自由发挥）")

# ---------------------------------------------------------------- 5 对话内自动联想
print("\n[5] recall_related：联想从按钮变成对话内自主行为")
app.set_ui({})                                # 无害调用，保持实例活跃
d = app.dh
d.store.set_owner("小明")
o = d.store.add_obs(1.0, "told", "text", "老王住在海淀区", source="用户")
d.store.write_fact("老王", "住址", "海淀区", 1.0, o, rel=1)
d.store.commit()
r = app.related_for("说起来老王最近怎么样")
ok("海淀区" in r and "老王" in r, "激活扩散捞出关联记忆（带来源标签）",
   (r or "")[:40].replace("\n", " / "))
names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS]
ok("recall_related" in names, "工具已注册（LLM 自主决定何时联想）")
ok(app.related_for("完全无关的话题量子涨落") == "",
   "无关联话题诚实返回空（不硬凑）")

# ---------------------------------------------------------------- 6 换头像
# 用户点相机徽标上传（前端 canvas 统一重编码成 JPEG dataURL）→ set_avatar 校验
# → 原子落库旁 avatar.jpg（不进 git）→ avatar_img 开关置 1（走 set_ui 通道）
print("\n[6] 用户换头像：格式校验 / 原子落盘 / 开关联动")
import base64 as _b64  # noqa: E402

ok(app.avatar_path() == os.path.join(tmp, "avatar.jpg"),
   "头像落在记忆库旁边（data/ 本地文件，不进 git）", app.avatar_path())

ok(app.set_avatar("data:image/png;base64,AAAA")["ok"] is False,
   "只收 JPEG dataURL（PNG/裸串拒绝）")
ok(app.ui_config()["avatar_img"] == 0, "失败上传不动现有开关")

TINY_JPEG = "data:image/jpeg;base64," + _b64.b64encode(
    b"\xff\xd8\xff\xe0" + b"\x00" * 16).decode()   # 魔数开头的最小 JPEG（服务端只做魔数验证）
ok(app.set_avatar(TINY_JPEG)["ok"] is True, "合法 JPEG dataURL 收下")
ok(app.ui_config()["avatar_img"] == 1, "上传成功 = 图片头像模式自动打开")
with open(app.avatar_path(), "rb") as f:
    head = f.read(3)
ok(head == b"\xff\xd8\xff", "落盘的是真 JPEG（魔数验证，不信 header）", str(head))

before = open(app.avatar_path(), "rb").read()
FAKE_JPEG = "data:image/jpeg;base64," + _b64.b64encode(b"definitely not a jpeg").decode()
ok(app.set_avatar(FAKE_JPEG)["ok"] is False, "魔数不对的假 JPEG 拒绝")
ok(open(app.avatar_path(), "rb").read() == before, "拒绝时不覆盖现有头像文件")
OVERSIZE = "data:image/jpeg;base64," + _b64.b64encode(
    b"\xff\xd8\xff" + b"\x00" * app.AVATAR_MAX_BYTES).decode()
ok(app.set_avatar(OVERSIZE)["error"] == "too-large", "超限（2MB 解码后）拒绝")
ok(open(app.avatar_path(), "rb").read() == before, "超限拒绝同样不动现有文件")

# ---------------------------------------------------------------- 7 摄像头
# 「看」是模型手里的工具（take_a_look）：工具循环挂请求 -> 页面长轮询取走
# -> getUserMedia 抓帧回传 -> 视觉模型描述 -> 亲眼经历入库。这里验后端交接
# 协议（describe_image 打桩——测试不真调视觉 API、不依赖 Key）。
print("\n[7] 摄像头 take_a_look：注册 / 诚实超时 / 交接握手 / 坏帧拒收")
import threading as _th  # noqa: E402

import vision.look as _vlook  # noqa: E402

names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS]
ok("take_a_look" in names, "眼睛工具已注册（模型自己决定何时看）")

app.CAM_LOOK_TIMEOUT_S = 0.2                      # 测试里超时收短
r = app._look_camera("测试")
ok("看不到" in r, "页面没开时诚实返回看不到（不编造）", r[:40])
ok(app.camera_poll(0)["pending"] is False, "超时后请求已下架（长轮询拿不到）")

app.CAM_LOOK_TIMEOUT_S = 5.0
_fake = {"desc": "测试看到的画面内容"}
_orig = _vlook.describe_image
_vlook.describe_image = (
    lambda uri, question="", timeout=90: _fake["desc"] + "（问:%s）" % question[:12])
try:
    box = {}
    th = _th.Thread(target=lambda: box.update(
        r=app._look_camera("桌面上有什么")), daemon=True)
    th.start()
    poll = app.camera_poll(2.0)
    ok(poll["pending"] is True and poll["question"] == "桌面上有什么",
       "长轮询立刻取到看请求（含问题）", str(poll))
    ok(app.camera_frame(poll["id"], "data:image/jpeg;base64,!") ["ok"] is True,
       "坏帧回传也收（交接不卡死）")
    th.join(timeout=3.0)
    ok("JPEG" in box.get("r", ""), "坏帧 -> 诚实文案而非异常", box.get("r", "")[:40])
    ok(app.camera_poll(0)["pending"] is False, "看完请求下架")

    th = _th.Thread(target=lambda: box.update(r2=app._look_camera("")), daemon=True)
    th.start()
    poll = app.camera_poll(2.0)
    ok(app.camera_frame(poll["id"], "data:image/jpeg;base64,"
                        + _b64.b64encode(b"hello").decode())["ok"] is True, "假 JPEG 回传")
    th.join(timeout=3.0)
    ok("不是真 JPEG" in box.get("r2", ""), "魔数不对的帧拒收", box.get("r2", "")[:40])

    th = _th.Thread(target=lambda: box.update(r3=app._look_camera("")), daemon=True)
    th.start()
    poll = app.camera_poll(2.0)
    ok(app.camera_frame("wrong-id", "data:image/jpeg;base64,AAAA")["error"]
       == "no-pending-request", "过期/错 id 拒收")
    ok(app.camera_frame(poll["id"], "data:image/jpeg;base64," + _b64.b64encode(
        b"\xff\xd8\xff" + b"\x01" * 64).decode())["ok"] is True, "真帧回传")
    th.join(timeout=3.0)
    ok(box.get("r3", "").startswith("测试看到的画面内容"),
       "帧 -> 视觉模型描述 -> 工具结果", box.get("r3", "")[:40])
    row = app.dh.store.con.execute(
        "SELECT payload FROM obs WHERE payload LIKE '[摄像头]%' "
        "ORDER BY obs_id DESC LIMIT 1").fetchone()
    ok(row is not None and "测试看到的画面内容" in row[0],
       "看到的内容作为亲眼经历入库（帧本身不落盘）", (row or [""])[0][:40])
finally:
    _vlook.describe_image = _orig
app.CAM_LOOK_TIMEOUT_S = 8.0

# ---------------------------------------------------------------- 8 音色克隆
# 用户录/传参考音 + 逐字文字稿 -> zero-shot 克隆成小星的音色。这里验服务层
# 协议（校验/落盘/热切换接线），不加载真模型——热应用打在注入的 stub 上。
print("\n[8] 用户克隆音色：校验 / 原子落盘 / 热切换 / 开关持久")
import io as _io  # noqa: E402

import numpy as _np  # noqa: E402
import soundfile as _sf  # noqa: E402


def _wav_durl(seconds):
    sr = 16000
    y = (_np.sin(2 * _np.pi * 220 * _np.linspace(0, seconds, int(sr * seconds)))
         * 0.3).astype("float32")
    buf = _io.BytesIO()
    _sf.write(buf, y, sr, format="WAV")
    return "data:audio/wav;base64," + _b64.b64encode(buf.getvalue()).decode()


class _StubTTS:
    def __init__(self):
        self.ref = None
        self.defaulted = False

    def use_reference(self, prompt_text, wav_path):
        self.ref = (prompt_text, wav_path)

    def use_default(self):
        self.defaulted = True


ok(app.set_voice_ref({"data": _wav_durl(1), "transcript": "太短"})["error"]
   == "bad-duration", "时长 <3s 拒（克隆不像）")
ok(app.set_voice_ref({"data": "data:audio/wav;base64,AAAA", "transcript": "x"})["error"]
   == "bad-format", "非 WAV dataURL 拒")
ok(app.set_voice_ref({"data": _wav_durl(5)})["error"] == "transcript",
   "没有逐字文字稿拒（克隆协议必须）")

stub = _StubTTS()
import time as _time  # noqa: E402
# 后台 TTS 加载线程（__init__ 拉起）完成时会覆写 _tts——先等它尘埃落定
# （ready/failed 都算），再注入 stub，热切换接线才是确定性断言
for _ in range(180):
    if app._tts_state in ("ready", "failed"):
        break
    _time.sleep(0.5)
app._tts, app._tts_state = stub, "ready"          # 注入：验热切换接线
if app._tts is not stub:                          # 冷机加载 >90s 时线程晚到覆写
    app._tts, app._tts_state = stub, "ready"      # 就再压回去一次（审查风险 4：
    _time.sleep(2)                                # fp16 后冷加载更久，stub 必须赢）
    if app._tts is not stub:
        app._tts, app._tts_state = stub, "ready"
r = app.set_voice_ref({"data": _wav_durl(5), "transcript": "今天天气不错"})
ok(r == {"ok": True, "on": 1}, "合法参考音收下并启用")
ok(os.path.isfile(app.voice_ref_path()), "参考音落在库旁 voice_ref.wav（不进 git）")
ok(app.voice_ref_meta() == {"on": 1, "transcript": "今天天气不错"}, "文字稿进 meta")
pt, wp = stub.ref
ok(pt.endswith("今天天气不错") and pt.startswith("You are a helpful assistant."),
   "克隆提示词 = 模板头 + 逐字文字稿", (pt or "")[:50])
ok(wp == app.voice_ref_path(), "热切换用的就是落盘那份参考音")

ok(app.set_voice_ref({"on": 0}) == {"ok": True, "on": 0}, "切回默认")
ok(stub.defaulted is True and app.voice_ref_meta()["on"] == 0, "默认音色热切换 + 开关持久")
ok(app.set_voice_ref({"on": 1}) == {"ok": True, "on": 1}, "参考音还在：一键再启用")
ok(app.set_voice_ref({"on": 1, "data": "junk"})["error"] == "transcript",
   "带 data 就走上传路径（脏数据被正常拒，不静默当开关）")
ok(app.state()["voice_ref"]["on"] == 1, "/api/state 带音色状态（前端设置区读它）")
app._tts, app._tts_state = None, "untried"        # 还原：别让 stub 泄进别的用例

# ---------------------------------------------------------------- [9] 口径对齐 + 对账回填
print("\n[9] 记忆计数同口径 + history 对账参数（防刷新丢回复，2026-11-15）")
# n_facts 与识海星星同口径：识海数 status != 'retracted' 的 fact（含被修正
# 的旧说法——星图上是暗星）。头栏原来只数 active，用户报告 6 vs 8 对不上
oid = app.dh.store.add_obs(__import__("time").time(), "told", "text",
                           "口径对齐测试行", source="用户", rel=1)
oid2 = app.dh.store.add_obs(__import__("time").time() + 1, "told", "text",
                            "增量回填测试行", source="小星", rel=1)
for st_ in ("active", "superseded"):
    app.dh.store.con.execute(
        "INSERT INTO fact(entity,predicate,value,valid_from,valid_to,status,"
        "src_obs,rel,conf,written_t,confirmed_t) "
        "VALUES('测试实体','测试谓词','%s',1000.0,NULL,?,? ,1,0.9,1000.0,1000.0)"
        % ("新值" if st_ == "active" else "旧值"), (st_, oid))
ok(app.state()["n_facts"] >= 2, "n_facts 数到 superseded（与识海星星同口径）")
ok(app.state()["last_told"] >= oid, "state.last_told = 最近对话 told 的 obs_id")
h = app.history_data()
ok(all("oid" in r for r in h["history"]), "history 每行带 oid（对账账本）")
h2 = app.history_data(after=oid)
ok(any(r["oid"] == oid2 for r in h2["history"])
   and all(r["oid"] > oid for r in h2["history"]),
   "after 参数：只回之后的行（增量回填用）")

app.shutdown()
print("\n全部通过：%d 项断言" % PASS)
