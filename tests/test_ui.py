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
# 2026-11-29 苹果化重构契约（用户裁决：配色按苹果语义色彻底重做）：每个
# 预设是一套完整 token 主题成套下发；默认「简白」= 苹果浅色口径（白底
# #FFFFFF/#F5F5F7 灰阶 + systemBlue #007AFF），「墨黑」= 暗面 elevation
# 阶梯 + systemBlue dark #0A84FF；表层面为半透明 rgba（控件层玻璃配方）。
ok(cfg["vars"]["--bg-a"] == "#FFFFFF" and cfg["vars"]["--accent"] == "#007AFF",
   "默认预设「简白」→ 苹果白 + systemBlue",
   "%s / %s" % (cfg["vars"]["--bg-a"], cfg["vars"]["--accent"]))
ok(all(k in cfg["vars"] for k in ("--surface-top", "--bubble-user", "--text",
                                  "--dim", "--line", "--accent-ink", "--mask-bg")),
   "预设是完整主题（表面/气泡/文字/描边/遮罩成套）")
ok(cfg["vars"]["--text"] == "#1D1D1F" and cfg["vars"]["--dim"] == "#6E6E73",
   "浅面文字走苹果 label/secondaryLabel 灰阶",
   "%s / %s" % (cfg["vars"]["--text"], cfg["vars"]["--dim"]))
ink = app.ui_config()
app.set_ui({"background": "ink"})
ink = app.ui_config()
ok(ink["vars"]["--bg-a"] == "#000000" and ink["vars"]["--accent"] == "#0A84FF"
   and ink["vars"]["--panel"] == "#2C2C2E",
   "「墨黑」= 苹果暗面 elevation + systemBlue dark",
   "%s / %s / %s" % (ink["vars"]["--bg-a"], ink["vars"]["--accent"], ink["vars"]["--panel"]))
neon = None
app.set_ui({"background": "neon"})
neon = app.ui_config()
ok(neon["vars"]["--bg-a"] == "#000000" and neon["vars"]["--accent"] == "#FF375F",
   "「蔷薇」转暗面 + 苹果 pink",
   "%s / %s" % (neon["vars"]["--bg-a"], neon["vars"]["--accent"]))
app.set_ui({"background": "deepspace"})   # 复位，别污染后面的默认断言
# 2026-11-28 改版：avatar_hue/intensity 参数退役（氛围走 PAD 自动通道，
# intensity 的 CSS 变量从来无人消费）；新增 avatar_svg（小星手绘头像）。
ok(cfg["avatar_svg"] == "", "出厂无手绘头像（emoji 字符脸）")

# ---------------------------------------------------------------- 2 白名单
print("\n[2] 白名单校验：非法背景/超界数值被钳制或拒绝")
app.set_ui({"background": "my-custom-css"})              # 非法预设
ok(app.ui_config()["background"] == "deepspace", "非法预设名拒绝（LLM 注不进 CSS）")
app.set_ui({"mood_glow": -3, "star_density": 2})
c = app.ui_config()
ok(c["mood_glow"] == 0.0 and c["star_density"] == 1.0,
   "数值钳制 0-1", str((c["mood_glow"], c["star_density"])))
ok("avatar_hue" not in c and "intensity" not in c,
   "色相/intensity 退役：不再进默认配置（旧库脏值前端也不再读）", str(sorted(c)))
app.set_ui({"avatar_emoji": "✨✨✨✨✨✨✨✨✨九个字"})
ok(len(app.ui_config()["avatar_emoji"]) <= 8, "头像内容限长（防塞整段话）")
app.set_ui({"avatar_img": 5})
ok(app.ui_config()["avatar_img"] == 1, "avatar_img 收敛为开关（真值→1）")
app.set_ui({"avatar_img": 0})
ok(app.ui_config()["avatar_img"] == 0, "avatar_img 关→0（出厂默认 0=emoji）")

# ---------------------------------------------------------------- 2.5 手绘头像
print("\n[2.5] set_own_avatar 的 SVG：白名单消毒 / 限长 / 诚实降级")
CLEAN = '<svg viewBox="0 0 64 64"><circle cx="32" cy="32" r="30" fill="#7c9cff"/></svg>'
app.set_ui({"avatar_svg": CLEAN})
ok(app.ui_config()["avatar_svg"] == CLEAN, "干净的 SVG 原样入库")
app.set_ui({"avatar_svg": '<svg onload="alert(1)"><script>evil()</script>'
                          '<circle r="5"/></svg>'})
kept = app.ui_config()["avatar_svg"]
ok("script" not in kept.lower() and "onload" not in kept.lower()
   and "<circle" in kept, "script 块与 on* 事件剥除，形状保留", kept[:60])
app.set_ui({"avatar_svg": '<svg><foreignObject><body>x</body></foreignObject>'
                          '<rect width="4" height="4"/></svg>'})
kept = app.ui_config()["avatar_svg"]
ok("foreignObject" not in kept and "<rect" in kept, "foreignObject 整块剥除")
app.set_ui({"avatar_svg": '<svg><a xlink:href="javascript:alert(1)">'
                          '<text>x</text></a></svg>'})
ok("javascript" not in app.ui_config()["avatar_svg"].lower(), "javascript: 协议剥除")
app.set_ui({"avatar_svg": '<svg><image href="https://evil.example/x.png"/></svg>'})
ok("https" not in app.ui_config()["avatar_svg"].lower(), "外链引用剥除（不发外联请求）")
app.set_ui({"avatar_svg": '<svg><style>@import "https://evil.example/x.css"'
                          '</style><rect width="4" height="4"/></svg>'})
kept = app.ui_config()["avatar_svg"]
ok("@import" not in kept and "<rect" in kept, "<style> 块整块剥除（@import 无处藏身）")
app.set_ui({"avatar_svg": '<svg><a xlink:href="&#106;avascript:alert(1)">'
                          '<text>x</text></a></svg>'})
ok("javascript" not in app.ui_config()["avatar_svg"].lower(),
   "实体编码的 javascript: 也被 href 白名单拍平")
app.set_ui({"avatar_svg": CLEAN})
_before_svg = app.ui_config()["avatar_svg"]
try:
    app.set_ui({"avatar_svg": "这不是一段 SVG，就是一段话"})
    ok(False, "画坏（非 SVG）应当被拒绝")
except ValueError:
    ok(True, "画坏（非 SVG）→ 抛错拒绝，旧脸未动")
ok(app.ui_config()["avatar_svg"] == _before_svg,
   "画坏拒绝后旧脸还在（不悄悄清空现有头像）")
try:
    app.set_ui({"avatar_svg": "<svg>" + "<circle/>" * 5000 + "</svg>"})
    ok(False, "超限（>6KB）应当被拒绝")
except ValueError:
    ok(True, "超限（>6KB）→ 同样抛错拒绝")
ok(app.ui_config()["avatar_svg"] == _before_svg, "超限拒绝后旧脸还在")
app.set_ui({"avatar_svg": ""})
ok(app.ui_config()["avatar_svg"] == "", "显式传空串 → 摘掉手绘脸（回字符脸）")
app.set_ui({"avatar_svg": CLEAN, "avatar_emoji": "🌙"})
c = app.ui_config()
ok(c["avatar_svg"] == CLEAN and c["avatar_emoji"] == "🌙", "SVG 与 emoji 两通道并存")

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
print("\n[4] LLM 工具表：UI 工具两件套（背景工具退役），schema 收紧")
names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS.fget(None)]
for n in ("set_own_avatar", "set_presence"):
    ok(n in names, "工具已注册：%s" % n)
ok("set_chat_background" not in names,
   "背景工具已退役（背景归用户六预设弹层；氛围走 PAD 自动通道）")
av_tool = next(t for t in ChatServer.VOICE_TOOLS.fget(None)
               if t["function"]["name"] == "set_own_avatar")
props = av_tool["function"]["parameters"]["properties"]
ok("svg" in props and "emoji" in props and "photo" in props,
   "头像工具三通道：svg（手画）/ emoji（字符脸）/ photo（开关用户照片）",
   str(sorted(props)))
ok("hue" not in props and "preset" not in props, "旧参数 hue/preset 已消失")
rr_props = next(t for t in ChatServer.VOICE_TOOLS.fget(None)
                if t["function"]["name"] == "recall_related"
                )["function"]["parameters"]["properties"]
ok("focus" in rr_props and "question" in rr_props,
   "联想工具两参数：focus（点名深挖）/ question（查询问题）")
# docstring 惯例锁定（2026-11-28 裁决：Google 风格——顶层行为描述 + Args: 段，
# 参数说明的唯一来源是 docstring，人读源码和 LLM 读 schema 是同一份）
for _t in ChatServer.VOICE_TOOLS.fget(None):
    _f = _t["function"]
    ok("Args:" not in _f["description"],
       "%s 顶层描述不带参数段（拆进 properties，不重复占 token）" % _f["name"])
    for _k, _p in _f["parameters"]["properties"].items():
        ok(bool(_p.get("description")),
           "%s.%s 参数说明来自 docstring Args:（Field 不再写说明）" % (_f["name"], _k))
# run_tool 的参数名翻译层：模型 args（svg/emoji/photo）→ set_ui 白名单键
# （avatar_svg/avatar_emoji/avatar_img）——旧版键名对不上，模型改了等于没改
from web.tools import run_tool, ToolContext as _TC  # noqa: E402
res = run_tool("set_own_avatar", {"emoji": "🌟", "photo": True}, _TC(set_ui=app.set_ui))
ok(app.ui_config()["avatar_emoji"] == "🌟" and app.ui_config()["avatar_img"] == 1,
   "模型参数经翻译层真正落到白名单（旧版假生效，这次是真的）", res[:60])
ok("已生效" in res, "真生效才回「已生效」")
res = run_tool("set_own_avatar", {"svg": "<svg><circle/></svg>" * 900},
               _TC(set_ui=app.set_ui))
ok("没改成" in res, "超限 SVG 诚实回话（旧脸未动，不再假报已生效）", res[:60])
res = run_tool("set_own_avatar", {"svg": ""}, _TC(set_ui=app.set_ui))
ok("已生效" in res and app.ui_config()["avatar_svg"] == "",
   "svg 传空串 = 显式摘脸（模型有路退档回字符脸）")
ok(run_tool("set_chat_background", {"preset": "ink"}, _TC(set_ui=app.set_ui))
   == "未知工具", "退役工具被调 → 诚实「未知工具」（模型能立刻知道该放弃）")
app.set_ui({"avatar_img": 0, "avatar_svg": "", "avatar_emoji": "🙂"})
# 复位：别让 [4] 的开关/脸泄进 [6]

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
names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS.fget(None)]
ok("recall_related" in names, "工具已注册（LLM 自主决定何时联想）")
ok(app.related_for("完全无关的话题量子涨落") == "",
   "无关联话题诚实返回空（不硬凑）")
r = app.related_for("今天天气真不错啊", focus="老王")
ok("海淀区" in r, "focus 点名深挖：本轮解析不出实体也挖得到点名的人")
r = app.related_for("说起来老王", question="老王住在哪个区")
ok("老王" in r, "question 通路：语义门在 hash 嵌入下诚实降级不炸")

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

names = [t["function"]["name"] for t in ChatServer.VOICE_TOOLS.fget(None)]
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

# ---------------------------------------------------------------- [10] 调教台
print("\n[10] 调教台：前端接线 / 草案不落库 / 一次性 / 幂等（2026-11-21）")
import json as _json                                          # noqa: E402
ST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                  "web", "static")
_html = open(os.path.join(ST, "index.html"), encoding="utf-8").read()
_css = open(os.path.join(ST, "style.css"), encoding="utf-8").read()
_js = open(os.path.join(ST, "app.js"), encoding="utf-8").read()
# 入口放成长面板底部——顶栏 gear 数必须还是 6（第 7 个会把动作菜单挤满）
ok(_html.count('class="gear"') == 6, "顶栏仍是 6 个 gear（入口不占顶栏）")
ok('id="btnTune"' in _html and "教他一个新习惯" in _html,
   "成长面板底部有调教入口")
for _id in ("tuneMask", "tuneText", "tuneStep1", "tuneStep2", "tuneStep3",
            "tuneDraftBody", "tuneActive", "btnTuneTry", "btnTuneCommit",
            "btnTuneBack", "btnTuneDone", "btnTuneClose", "tuneCount"):
    ok('id="%s"' % _id in _html, "调教台元素存在：#" + _id)
# 摘要有 display 的盒子必须自带 [hidden] 规则（本项目硬约定，踩过坑）
ok(".tune-step[hidden] { display: none; }" in _css,
   "CSS 有 .tune-step[hidden]（否则 display 盖过 hidden）")
ok(".tune-input" in _css, "textarea 单独写样式（.modal input 不作用于它）")
# 两段式：解析与落地是两个独立请求
ok('fetch("/api/tune/parse"' in _js, "app.js 调 /api/tune/parse")
ok('fetch("/api/tune/commit"' in _js, "app.js 调 /api/tune/commit")
ok('fetch("/api/tune/revoke"' in _js, "app.js 调 /api/tune/revoke")
ok('fetch("/api/tune")' in _js, "app.js 读 /api/tune 列表")
ok('body: JSON.stringify({ draft_id: tuneDraftId })' in _js,
   "commit 只传 draft_id（不重传正文——服务端那份才是真值）")
ok('tuneDraftId = "";' in _js, "草案提交后前端即清 id（防双击重复提交）")
# 降级文案纪律：不用「失败/错误/无法解析/不支持」。
# 只查非注释行——注释里写纪律本身（「不说失败」）是允许的。
# 切片到绑定区为止：调教段之后还有头像/录音等旧代码，它们的文案不归这里管
_tune_seg = _js[_js.index("---------- 调教台"):_js.index('$("btnSettings")')]
_tune_js = "\n".join(ln for ln in _tune_seg.splitlines()
                     if not ln.strip().startswith("//"))
ok("失败" not in _tune_js and "错误" not in _tune_js,
   "调教台文案不出现「失败/错误」（用户没做错事）")
ok("没听懂" in _tune_js or "没拆开" in _tune_js, "降级用「没听懂/没拆开」这类说法")
ok("这次只能" in _tune_js, "无 Key 时文案是「这次只能按关键词拆」")

# 草案不落库：parse 后库里 directive 表必须还是空的
_n0 = len(app.dh.store.directive_rows())
_p1 = app.tune_parse(dict(text="以后说话短一点，不要用感叹号"))
ok(_p1.get("draft_id"), "parse 返回 draft_id")
ok(len(app.dh.store.directive_rows()) == _n0, "草案不落库（parse 后账本行数不变）",
   "%d → %d" % (_n0, len(app.dh.store.directive_rows())))
# commit 一次性
_c1 = app.tune_commit(_p1["draft_id"])
ok(_c1.get("ok") is True, "commit 成功")
ok(app.tune_commit(_p1["draft_id"]).get("error") == "no-such-draft",
   "同一 draft 只能提交一次（一次性）")
# revoke 幂等
_rid = [r for r in app.tune_list()["tunes"] if r["live"]][0]["id"]
ok(app.tune_revoke(_rid)["revoked"] is True, "撤销生效条目")
ok(app.tune_revoke(_rid)["revoked"] is False, "重复撤销幂等不抛错")
# 容量闸口径
ok(app.tune_list()["limits"]["active_max"] > 0, "list 报出活跃上限")
# 草案缓存不住在库里：TTL 与上限都可查
ok(app._drafts.ttl > 0 and app._drafts.cap > 0, "DraftCache 有 TTL 与容量上限",
   "ttl=%.0f cap=%d" % (app._drafts.ttl, app._drafts.cap))

# 前端确定性样式（回复分段+错字，2026-11-28）：三件套与豁免词表源码级锁定
# ——审查 P2-8 的教训：活路径双份文字的 P0 正是漏在「样式算法零测试覆盖」
ok("function styleSegments" in _js and "function splitReply" in _js
   and "function applyTypos" in _js, "前端样式三件套就位（确定性纯函数）")
ok("hashSeed" in _js and "mulberry32" in _js,
   "确定性 PRNG 就位（活渲染/刷新/对账三路一致的根）")
ok("LEDGER_RE" in _js and "记进心里" in _js and "改口" in _js,
   "账本话豁免词表在前端（严肃流程不错字不拆泡）")

# ---------------------------------------------------------------- [11] 人设卡
print("\n[11] 人设卡：前端接线（2026-11-21）")
ok('id="btnCard"' in _html, "成长面板有人设卡入口")
ok('id="cardMask"' in _html, "cardMask 弹窗存在")
for _id in ("cardText", "cardStep1", "cardStep2", "cardDraftBody",
            "cardNow", "btnCardTry", "btnCardClear", "btnCardClose",
            "cardCount", "cardResult"):
    ok('id="%s"' % _id in _html, "人设卡元素存在：#" + _id)
ok(".tune-step[hidden] { display: none; }" in _css,
   "卡段复用 .tune-step 的 [hidden] 硬约定")
ok(".card-input" in _css, "card-input textarea 样式单独写了")
ok(".card-now" in _css, "当前卡预览样式存在")
ok('id="cardText" class="card-input" maxlength="2000"' in _html,
   "卡输入框上限 2000（与 config.PERSONA_CARD_MAX 一致）")
ok('fetch("/api/persona/card"' in _js, "app.js 调 /api/persona/card")
ok('fetch("/api/persona/card/clear"' in _js, "app.js 调 /api/persona/card/clear")
ok('maxlength="2000"' in _html and 'maxlength="400"' in _html,
   "两个上限并存：卡 2000 / 逐条调教 400")
# 动态：贴卡 → 读回 → 撕掉
_cs = app.card_set(dict(text="【你的信息】姓名：温杳。\n【我的信息】姓名：小林。"))
ok(_cs["ok"] is True and len(_cs["sections"]) == 2, "API 贴卡（两段）")
ok(app.card_get()["n"] == len("【你的信息】姓名：温杳。\n【我的信息】姓名：小林。"),
   "API 读回字数一致")
ok(app.card_clear()["removed"] is True, "API 撕卡")
ok(app.card_get() is None, "撕后 None")

# 长卡回归（2026-11-28）：卡 > 900 字预算时截断分支曾有字符串拼接断线——
# TypeError 被 summary_text 的 except 静默吞掉，整张卡从提示词里蒸发，
# 用户贴了人设卡小星却用出厂人格答话（实测踩坑）
from dh.growth.card import PersonaCard as _PC                      # noqa: E402
from dh.llm_bridge import build_system_prompt as _bsp              # noqa: E402
_long = "【你的信息】\n姓名：温杳\n性格：测试长卡。\n" + "设定细节。" * 200
ok(app.card_set(dict(text=_long))["ok"] is True, "贴长卡（超过 900 字预算）")
blk = _PC(app.dh.store).prompt_block()
ok("姓名：温杳" in blk and "被截断" in blk, "长卡截断且出声（不静默蒸发）")
_p = _bsp(app.dh, "介绍一下你的身世")
ok("按用户贴给你的人设卡扮演" in _p and "姓名：温杳" in _p,
   "长卡在聊天提示词里真实生效（身份行与卡段同在）")
ok(app.card_clear()["removed"] is True, "撕长卡")
ok(app.card_get() is None, "撕后 None（长卡）")

# ---------------------------------------------------------------- [12] 空态首页
print("\n[12] 空态首页 hero：只在窗口空时展示（用户裁决 2026-11-29）")
# 显隐铁律：判定基准 = 窗口有没有 .msg（含游移泡），挂在全部消息写入点
for _id in ("hero", "heroDate", "heroTitle", "heroSub", "heroNFact",
            "heroNObs", "heroMood", "heroWander", "chipResume",
            "chipNow", "chipMem", "heroAvaImg", "dtMood"):
    ok('id="%s"' % _id in _html, "空态首页元素存在：#" + _id)
ok('<section class="hero" id="hero" hidden>' in _html,
   "hero 天生 hidden（首帧不闪）")
ok('document.querySelector("#chat .msg")' in _js,
   "hero 判定基准 = 窗口 .msg（游移泡也算聊天记录）")
ok(_js.count("syncHero();") >= 5,
   "syncHero 挂满消息写入点（addBubble/addWander/addVoice/回填/还原/清屏）")
ok("renderHero(s);" in _js, "refreshState 每拍喂 hero 数据")
# 三个 chip 全部零 API：预填/开面板，绝不直接发送
ok('接着上次聊的「${lastTopic}」——' in _js, "话题 chip 预填不发送")
ok('i.value = "此刻："' in _js, "记录此刻 chip 预填不发送")
ok('$("chipMem").addEventListener("click", () => openMemories());' in _js,
   "翻翻回忆 chip 开记忆面板")
# 非空态逐像素不变：dt 标签只在 body.hero-on 展开，hero 走 token+字面回退
ok("body.hero-on .dt-label" in _css and "body.hero-on .detail-toggle" in _css,
   "此刻胶囊标签只在空态展开（有对话后按钮与旧版一致）")
# grabber 三档循环（深测 2026-11-29 抓的 bug 防回归）：默认档无类名，
# findIndex 给 -1 时 (−1+1)%3=0 永远指回默认档——从默认档点不出任何反应。
# 修复后必须显式把无类归位到档 0
ok("modal.classList.contains(\"detent-half\") ? 2" in _js
   and "findIndex" not in "".join(
       ln for ln in _js.splitlines()
       if "grabber" in ln or "DETENTS" in ln or "detent" in ln),
   "grabber 三档循环：无类=默认档归位 0（深测 bug 防回归）")
ok("var(--mood-hue, 45)" in _css and "var(--r-panel, 20px)" in _css,
   "hero 样式 token 带字面回退（7d18172 纪律）")
# 服务端字段：今天的经历增量 + 上次话题
_st = app.state()
ok(isinstance(_st.get("n_obs_today"), int) and _st["n_obs_today"] >= 0,
   "state.n_obs_today = 今天 0 点起的经历增量")
_lt2 = _st.get("last_topic")
ok(_lt2 is None or (isinstance(_lt2, str) and len(_lt2) >= 6),
   "state.last_topic = 最近一条 ≥6 字的用户原话（无则 None）")

app.shutdown()
print("\n全部通过：%d 项断言" % PASS)
