# -*- coding: utf-8 -*-
"""小星网页端的服务层：把 DigitalHuman 单例挂到可复用的 Python 对象上。

职责：对话主流程（快路径点查 / 慢路径 LLM）、动态记忆修正、后台 LLM 补记、
空闲心智游移线程、联想（激活扩散）、识海真值投影、记忆修正/撤回面板、设置。
HTTP 编排在 server.py（薄层）；LLM 请求在 llm_client.py。

情绪呈现的三个调研依据（dh/IMPLEMENTATION.md 同款出处风格）：
    Valdez & Mehrabian 1994  亮度/饱和度驱动唤醒感知，色相主导愉悦响应
                             -> 效价映射色相（暖橙/冷蓝），唤醒映射辉光
    Emerald 2024 "golden zone" 情绪表达过度反而失真 -> 表达克制：状态条+微色变
    Pezenka 2024 / USF 2022  情绪表达提升拟人化与温暖 -> 回复节奏是文字聊天的韵律通道
"""
import base64
from contextvars import ContextVar
from collections import OrderedDict
import json
import os
import re
import sys
import threading
import time
import uuid

_camera_original = ContextVar("camera_original", default="")
_camera_routes = ContextVar("camera_routes", default=None)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dh import DigitalHuman, MemoryStore  # noqa: E402
from dh import config  # noqa: E402
from dh.context import collect_context
from dh.llm_bridge import (apply_appraisal, assess_event, build_system_prompt,
                           llm_route_question, offline_reply,
                           parse_appraisal, register_owner_if_intro, tone_block)  # noqa: E402
from dh.core.tick import looks_like_question  # noqa: E402
from dh.growth import creed as creed_mod      # noqa: E402  三观信条（第四本账）
from dh.growth import reflect as reflect_mod  # noqa: E402  表达自反思
from dh.brain import policy as mind_policy   # noqa: E402  主图的路由策略（大脑）

import numpy as np  # noqa: E402

# 工具箱：@tool 装饰器声明（tools.py）+ langgraph 循环（tool_agent.py）
from . import tool_agent                      # noqa: E402
from .tool_agent import ToolAgent             # noqa: E402
from .tools import ToolContext, TOOL_NOTE, DirectReply     # noqa: E402

try:
    from llm_client import LLMClient, DEFAULT_BASE_URL, DEFAULT_MODEL  # noqa: E402
except ImportError:     # 以包方式导入（import web.chat_service）时走命名空间包路径
    from web.llm_client import LLMClient, DEFAULT_BASE_URL, DEFAULT_MODEL  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(HERE, "api_settings.local.json")

# PAD 离散标签锚点（Mehrabian & Russell 1974 情绪集 / Russell 1980 环状模型，
# 坐标取 [-1,1] 近似值）。设计纪律：内部永远是向量，离散标签只在输出时生成。
PAD_ANCHORS = [
    ("喜悦", (0.8, 0.3, 0.3)), ("兴奋", (0.6, 0.8, 0.2)),
    ("满足", (0.7, -0.3, 0.4)), ("平静", (0.3, -0.5, 0.1)),
    ("自豪", (0.4, 0.4, 0.8)), ("无聊", (-0.3, -0.6, -0.2)),
    ("低落", (-0.7, -0.4, -0.3)), ("沮丧", (-0.8, -0.1, -0.4)),
    ("焦虑", (-0.5, 0.6, -0.7)), ("恼火", (-0.6, 0.7, -0.3)),
    ("紧张", (-0.3, 0.5, -0.6)), ("委屈", (-0.45, 0.15, -0.6)),
    ("自责", (-0.55, 0.35, 0.35)),          # 搞砸了的是自己（D 升：我有控制权）
    ("不安", (0.1, 0.8, -0.2)),             # 高唤醒轻微正效价：被吓到后的余悸
]


def pad_label(p, a, d):
    """离散标签 = PAD 空间最近邻。靠近原点一律叫平静（黄金区间：别过度表达）。"""
    import math
    if math.sqrt(p * p + a * a + d * d) < 0.15:
        return "平静"
    best, bd = "平静", 1e9
    for name, (ap, aa, ad) in PAD_ANCHORS:
        dist = (p - ap) ** 2 + (a - aa) ** 2 + (d - ad) ** 2
        if dist < bd:
            best, bd = name, dist
    return best


def pad_emoji(p, a):
    """表情读 A+P（DESIGN §4.3 表情出口）。"""
    if p > 0.3:
        return "😄" if a > 0.3 else "😊"
    if p < -0.3:
        return "😠" if a > 0.5 else "😔"
    if a > 0.5:
        return "😯"
    return "🙂"


# ---------------------------------------------------------------- 手绘头像消毒
# set_own_avatar 的 svg 参数是 LLM 生成的源码，最终 innerHTML 进聊天页（同源
# 环境，脚本一旦注入就能替用户调 /api/*）——入库前白名单式剥除：
#   1. 可执行容器整块剥（script/foreignObject/iframe/embed/object/use——
#      use 能外链拉远程 SVG，一并禁掉）
#   2. on* 事件属性 / javascript: 协议 / 外部 http(s) 引用
# 限长 6KB（一张手绘头像绰绰有余；塞不下就是塞多了）。画不出来/超限返回
# 空串 = 前端回退 emoji 脸，诚实降级而不是报错打断对话。
AVATAR_SVG_MAX = 6144

# 两段式剥除：先整块（开标签到闭合标签，内容一起没），再兜底剥残标签
# （只开了没闭的、自闭合的、孤儿闭合标签）。单段式用 /?> 兜底会被开标签
# 自己的 > 抢先命中，只剥掉 <script> 留下正文——实测踩过。
_SVG_BLOCK_RE = re.compile(
    r"<\s*(script|foreignObject|iframe|embed|object|use|style)\b[^>]*>"
    r"[\s\S]*?</\s*\1\s*>", re.I)
_SVG_TAG_RE = re.compile(
    r"</?\s*(script|foreignObject|iframe|embed|object|use|style)\b[^>]*?/?>",
    re.I)
_SVG_EVENT_RE = re.compile(r"\son[a-z]+\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.I)
_SVG_JS_RE = re.compile(r"javascript\s*:", re.I)
_SVG_EXTREF_RE = re.compile(
    r"(href|xlink:href|src)\s*=\s*[\"'](?:https?:)?//[^\"']*[\"']", re.I)
# href 白名单：只留 # 开头的文档内片段引用——javascript:/data:/实体编码
# （&#106;avascript:）等一切花活统一拍成 "#"，比逐种追杀省心
_SVG_HREF_RE = re.compile(
    r"(href|xlink:href)\s*=\s*([\"'])(?!#)[^\"']*\2", re.I)
_SVG_CSSURL_RE = re.compile(r"url\(\s*[\"']?(?:https?:)?//[^)]*\)", re.I)


def sanitize_avatar_svg(svg):
    """LLM 手绘 SVG 头像入库前消毒：剥可执行容器/事件/外链，限长。
    返回消毒后的源码；没画出 SVG 或超限返回 ""（调用方保留旧脸，
    run_tool 的回话会向模型说明——不悄悄清空）。"""
    svg = (svg or "").strip()
    if not svg or len(svg.encode("utf-8")) > AVATAR_SVG_MAX:
        return ""
    if "<svg" not in svg.lower():
        return ""
    svg = _SVG_BLOCK_RE.sub("", svg)
    svg = _SVG_TAG_RE.sub("", svg)
    svg = _SVG_EVENT_RE.sub("", svg)
    svg = _SVG_JS_RE.sub("", svg)
    svg = _SVG_EXTREF_RE.sub("", svg)
    svg = _SVG_HREF_RE.sub(lambda m: m.group(1) + '="#"', svg)
    svg = _SVG_CSSURL_RE.sub("url()", svg)
    return svg if "<svg" in svg.lower() else ""


def mood_snapshot(dh):
    st = dh.affect.state
    p, a, d = st.p, st.a, st.d
    sp = dh.affect.outlets()["speech"]
    return dict(p=round(p, 3), a=round(a, 3), d=round(d, 3),
                label=pad_label(p, a, d), emoji=pad_emoji(p, a),
                slow_p=round(dh.affect.slow.p, 3),
                recall_p=round(dh.affect.recall_state().p, 3),
                mode=dh.affect.last_mode,
                rate=sp["rate"], pitch=sp["pitch"], energy=sp["energy"],
                lang=dh.affect.outlets()["language"])


class ChatServer:
    """把 DigitalHuman 单例挂到 HTTP 上。store/settings 路径可注入（测试用）。

    idle_seconds > 0 时起一个后台线程：空闲够久就跑第 7 步
    （巩固 + 心智游移），游移产出经 /api/state 推给前端主动开口。
    """

    def __init__(self, store_path=None,
                 settings_path=SETTINGS_PATH, seed=0,
                 idle_seconds=None, extractor=None):
        # 库钉在项目内（由代码位置推导，不随启动目录漂移——不污染别处）
        if store_path is None:
            store_path = os.path.join(ROOT, "data", "xiaoxing.db")
        os.makedirs(os.path.dirname(os.path.abspath(store_path)) or ".", exist_ok=True)
        self.store_path = store_path     # 用户上传的头像也落在库旁边（同目录 data/）
        store = MemoryStore(store_path)
        self.dh = DigitalHuman(store=store, seed=seed)
        # 向量索引对齐：库里的 vec 表是真值，data/chroma 是派生物。
        # 进程被强杀 / 首次接入 / 换了嵌入模型时数量会对不上，这里补齐。
        # 放在构造里（异步）：重建 10 万条要几十秒，不能挡启动
        threading.Thread(target=self._sync_index, daemon=True).start()
        self.llm = LLMClient(settings_path)
        if getattr(self.dh, "memory_v2", None) is not None:
            # 仅挂载客户端，不在构造期自动拉起后台联网线程（避免离线单测误调 API；
            # 真实服务启动时由 web/server.py 显式 start_async_refiner）
            self.dh.memory_v2.llm_client = self.llm
        self.settings_path = settings_path
        self.history = []          # 本页会话的消息（内存里，刷新不丢，重启丢）
        # 内存纪律：history 只写不读（前端显示走 history_data() 从经历层
        # 重建，LLM 上下文走 state["messages"]），保留它只是为了测试与调试
        # 方便——所以 (a) 不存语音的 base64 data（每条 ~1.2MB，存 id 即可，
        # 回放凭 id 走回听缓存复活）；(b) 尾部截断封顶，长会话不吃内存。
        self.HISTORY_CAP = 400     # 条数上限（200 轮对话）
        # 语音回听缓存：聊天语音的音频只过内存不落盘（设计纪律）。优先存
        # Redis（本机常驻服务，TTL 1 小时到期自动清，后端重启也不丢）——
        # Redis 不可用自动退回进程内存（重启即清）。惰性连接：用的时候才试。
        self._voice_redis = None
        self._voice_mem = OrderedDict()
        self.idle_seconds = (config.IDLE_WANDER_S if idle_seconds is None
                             else idle_seconds)
        self.last_activity = time.time()
        self.last_wander = None    # dict(t, thoughts, touched)
        self.activations = []      # 识海：真实发生的点亮事件（对话扩散/游移路径）
        self.last_user_text = ""
        self.extractor = extractor            # 可注入 Mock（测试）
        self._extract_busy = threading.Semaphore(1)
        self.last_late_extract = None
        self.last_cited = []                  # 上一轮回复引用的事实行（动态修正锚）
        # 调教台（第五本账）：草案住内存——账本记事实，草案不是事实。
        # 落库的代价是 append-only 删不掉的永久垃圾行 + 读侧多一个过滤分支。
        from dh.growth.tune import DraftCache
        self._drafts = DraftCache()
        self.TUNE_TEXT_MAX = config.TUNE_TEXT_MAX
        self.TUNE_MAX_STYLES = config.TUNE_MAX_STYLES
        self.TUNE_MAX_TRAITS = config.TUNE_MAX_TRAITS
        self.TUNE_MAX_ACTIVE = config.TUNE_MAX_ACTIVE
        # 异步打断：epoch = 用户输入的轮次；LLM 在锁外飞时来了新话 -> 旧话标记「迟到」
        self._chat_epoch = 0
        self._inflight_epoch = None
        self._inflight_question = None
        # 语音：模型惰性加载（首次十几秒），失败记住原因不再重试
        self._tts = None
        self._tts_state = "untried"           # untried / ready / failed
        self._tts_error = None
        self._tts_lock = threading.Lock()
        self._speak_lock = threading.Lock()   # 合成同一时刻只跑一条（模型非线程安全）
        # 摄像头（take_a_look）：请求/帧的交接槽——模型在工具循环里挂请求等帧，
        # 页面前端长轮询取请求、getUserMedia 抓一帧回传。帧只过内存不落盘。
        self._camera_req = None               # dict(id, question, frame, err, evt) | None
        self._camera_lock = threading.Lock()
        self._stop = threading.Event()
        if self.idle_seconds and self.idle_seconds > 0:
            self._th = threading.Thread(target=self._wander_loop, daemon=True)
            self._th.start()
        # 表达自反思（dh/growth/reflect.py 提供逻辑，这里只是 daemon 宿主——
        # dh/ 全库零线程纪律）：空闲时重读自己的回复，沉淀自我认知
        if config.SELF_REFLECT_ON:
            self._reflect_th = threading.Thread(target=self._reflect_loop,
                                                daemon=True)
            self._reflect_th.start()
        # 语音模型后台预热：模型自己决定发语音的那一下，等的是秒级合成，
        # 不是几十秒加载
        threading.Thread(target=self._get_tts, daemon=True).start()

    def stop(self):
        """停后台线程（测试清理用）。join 等它退出，别跟关库赛跑。"""
        self._stop.set()
        for name in ("_th", "_reflect_th"):
            th = getattr(self, name, None)
            if th is not None and th.is_alive():
                th.join(timeout=2.0)

    def shutdown(self):
        """优雅关闭：停线程 + 存情绪状态 + 提交合并 WAL + 关库。"""
        self.stop()
        try:
            self.dh.save_affect()      # 情绪状态 + 墙钟锚（重启后继续衰减）
        except Exception:              # noqa: BLE001
            pass
        try:
            self.dh.store.close()      # close 内含 commit + TRUNCATE checkpoint
        except Exception:              # noqa: BLE001
            pass

    def _voice_stub(self, voice):
        """语音条的 history 存根：丢掉 base64 data（大头），保留 id/秒数/
        语气——data 只该活在回听缓存（Redis TTL 1h / _voice_mem cap 24）。"""
        if not isinstance(voice, dict):
            return voice
        return {k: voice[k] for k in ("id", "seconds", "tone")
                if k in voice}

    def _trim_history(self):
        """尾部截断：history 超过 HISTORY_CAP 就丢最老的（纯防御，
        正常没人读它；截断保证长会话/长开服务的内存不随轮数线性涨）。"""
        if len(self.history) > self.HISTORY_CAP:
            del self.history[:len(self.history) - self.HISTORY_CAP]

    def _sync_index(self):
        """后台对齐向量索引。失败静默——检索会退回 numpy 暴力扫。"""
        try:
            with self.dh.store.lock:
                info = self.dh.store.sync_vecindex()
            if info:
                print("[vecindex] %s" % info, flush=True)
        except Exception as e:                      # noqa: BLE001
            print("[vecindex] 同步失败（检索降级为暴力扫）：%s" % e, flush=True)

    def _wander_loop(self):
        """两件不同的事，同一个线程：

        1. **情绪时钟**（每 60 秒，2 µs）：没人说话时也让情绪继续往基线走。
           `tick()` 的 affect 步进在 `for item in attended:` 循环内，没有感知
           进注意就一步不走——没这个时钟，服务开着但没人聊天时情绪是冻住的。
        2. **第 7 步**（空闲 idle_seconds，~1 ms）：巩固 + 心智游移。
        """
        last_clock = time.time()
        while not self._stop.is_set():
            time.sleep(1.0)
            if time.time() - last_clock >= config.EMO_CLOCK_S:
                try:
                    with self.dh.store.lock:
                        self.dh.affect_clock()
                    last_clock = time.time()
                except Exception:                  # noqa: BLE001
                    last_clock = time.time()
            if time.time() - self.last_activity < self.idle_seconds:
                continue
            try:
                with self.dh.store.lock:
                    res = self.dh.idle(t=time.time())
                    # 游移/巩固也把情绪锚存档，并与本轮写入同一 commit。
                    # ⚠ 这里曾经在锁外单独调 save_affect() 而全程无 commit：
                    # offline.consolidate/wander 写的 obs、set_meta 写的
                    # affect_state 都只 execute 不提交（dh/ 全库零 commit
                    # 纪律，提交本该由宿主做），于是空闲游移跑一次，服务
                    # 进程就永久挂着一个未提交的写事务——外部任何进程
                    # （sqlite3 CLI / 脚本 / 备份）一律 `database is locked`，
                    # 而进程内自带连接照常可写，症状看着像「锁时好时坏」。
                    # 2026-12-01 实测：外部 BEGIN IMMEDIATE 60 次全失败，
                    # 服务自身 /api/forget 正常。加 commit 后外部立刻能写。
                    self.dh.save_affect()
                    self.dh.store.commit()
            except Exception:                          # noqa: BLE001
                self.last_activity = time.time()
                continue
            self.last_activity = time.time()           # 游移完重新计时
            w = res.get("wander") or {}
            # 被打断的话题：最新一条打断锚还没被「已补答/已续上」盖掉 ->
            # 空闲+当前心情下主动提起来（虚拟人自己看着心情在未来提取）
            try:
                row = self.dh.store.con.execute(
                    "SELECT payload FROM obs WHERE kind='infer' AND channel='meta' "
                    "ORDER BY obs_id DESC LIMIT 1").fetchone()
                if row and "插了话" in row["payload"]:
                    w.setdefault("thoughts", []).insert(
                        0, row["payload"][:44] + "——要接着聊吗")
            except Exception:                          # noqa: BLE001
                pass
            if w.get("thoughts"):
                self.last_wander = dict(t=time.time(),
                                        thoughts=w["thoughts"][:3],
                                        touched=w.get("touched", 0),
                                        deep=w.get("deep", False))
                if w.get("seen"):
                    acc = {k: min(1.0, v / 3.0) for k, v in w["seen"].items()}
                    self.push_activation("游移", acc)

    def _wander_note(self):
        """游移后的「想起过」注：刚独处游移完且还没消费过时，把想起的事
        递给下一轮对话——接得上话头就自然提一句「说起来」，接不上别硬提。
        只在内存（last_wander + 水位），不碰任何存储；联想内容本体另有
        obs(infer) 行落底（offline.wander 写回），这里的注是消费性的一次。"""
        w = self.last_wander
        if not w:
            return ""
        t = w.get("t", 0.0)
        if time.time() - t > config.WANDER_NOTE_WINDOW_S:
            return ""
        if t <= getattr(self, "_wander_note_served", 0.0):
            return ""
        self._wander_note_served = t            # 消费一次即止：别每轮都递
        thoughts = "；".join(w.get("thoughts", [])[:2])[:120]
        if not thoughts:
            return ""
        return ("【刚才没人说话，你自己想起了些事：%s。"
                "这轮聊得上的话可以自然提一句「说起来」，聊不上就别硬提。】"
                % thoughts)

    def _reflect_loop(self):
        """表达自反思的后台宿主（逻辑在 dh/growth/reflect.py——dh/ 零线程）。

        两道门：无 Key 静默跳过（configured() 惯例）；对话进行中不跑
        （last_activity > 90s），LLM 在锁外飞，不跟聊天抢锁。"""
        while not self._stop.is_set():
            if not config.SELF_REFLECT_ON or not self.llm.configured():
                self._stop.wait(60.0)
                continue
            if time.time() - self.last_activity < 90.0:
                self._stop.wait(15.0)
                continue
            try:
                reflect_mod.review_once(
                    self.dh,
                    lambda s, u: self.llm.chat(s, u, temperature=0.1,
                                               max_tokens=800))
            except Exception:                  # noqa: BLE001
                pass                           # 自反思失败不影响任何主流程
            self._stop.wait(60.0)

    # ------------------------------------------------ 前端 UI（小星可自改）
    # 安全红线：工具参数只收枚举名和钳制数值，绝不收自由 CSS/HTML——
    # LLM 幻觉再离谱也注入不了页面。真值入 meta（ui_config），前端轮询
    # /api/state 带回应用：网页版/桌面版下一拍同步生效，重启保留。
    # 安全红线：工具参数只收枚举名和钳制数值，绝不收自由 CSS/HTML——
    # LLM 幻觉再离谱也注入不了页面。真值入 meta（ui_config），前端轮询
    # /api/state 带回应用：网页版/桌面版下一拍同步生效，重启保留。
    # 2026-11-29 苹果化重构（用户裁决：配色按苹果语义色彻底重做）：
    # 每个预设仍是一套**完整 token 主题**（成套下发，前端 dumb-apply），
    # 色值全换苹果系统色——明面灰阶走 #FFFFFF/#F5F5F7、文字 #1D1D1F/
    # #6E6E73（苹果 label/secondaryLabel），暗面走 #000/#1C1C1E/#2C2C2E
    # elevation 阶梯；表层面（--surface-top）改半透明 rgba 供控件层玻璃
    # 配方（backdrop-filter）起作用。键名全部不动（已存配置兼容），
    # 六预设 = 明暗面 × 苹果系统色 accent：blue/teal/orange/pink。
    _LIGHT = dict(  # 浅色主题公共面（苹果 light 口径）
        **{"--bg-a": "#FFFFFF", "--bg-b": "#F5F5F7",
           "--surface-top": "rgba(255, 255, 255, 0.78)", "--bubble-ai": "#F2F2F7",
           "--bubble-user": "#E9E9EB", "--panel": "#FFFFFF", "--panel2": "#F2F2F7",
           "--text": "#1D1D1F", "--dim": "#6E6E73", "--line": "rgba(0, 0, 0, 0.08)",
           "--accent-ink": "#FFFFFF", "--mask-bg": "rgba(0, 0, 0, 0.35)"}
    )
    _DARK = dict(   # 深色主题公共面（苹果 dark elevation 口径）
        **{"--bg-a": "#000000", "--bg-b": "#1C1C1E",
           "--surface-top": "rgba(44, 44, 46, 0.72)", "--bubble-ai": "#2C2C2E",
           "--bubble-user": "#3A3A3C", "--panel": "#2C2C2E", "--panel2": "#3A3A3C",
           "--text": "#F5F5F7", "--dim": "#98989D", "--line": "rgba(255, 255, 255, 0.10)",
           "--accent-ink": "#FFFFFF", "--mask-bg": "rgba(0, 0, 0, 0.50)"}
    )
    UI_BACKGROUNDS = {
        "deepspace": dict(name="简白", vars={**_LIGHT, "--accent": "#007AFF"}),
        "ink":       dict(name="墨黑", vars={**_DARK, "--accent": "#0A84FF"}),
        "aurora":    dict(name="极光", vars={**_LIGHT, "--accent": "#0090A8"}),
        "sunrise":   dict(name="暖阳", vars={**_LIGHT, "--accent": "#E08600"}),
        "mist":      dict(name="晨雾", vars={**_LIGHT, "--bg-b": "#EEF1F5",
                                             "--accent": "#0071E3"}),
        "neon":      dict(name="蔷薇", vars={**_DARK, "--accent": "#FF375F"}),
    }
    UI_DEFAULTS = dict(avatar_emoji="🙂", avatar_svg="", background="deepspace",
                       mood_glow=0.5, star_density=0.5,
                       avatar_img=0)   # 1=头像用 /avatar.jpg 图片（装图是用户
                                       # 动作；LLM 只能开关，不能指路径——
                                       # 与「只收枚举/数值」的安全红线一致）
                                       # avatar_hue/intensity 已退役（2026-11-28）：
                                       # 色相/辉光走 PAD 自动通道，intensity 的
                                       # CSS 变量从来无人消费

    def ui_config(self):
        cfg = dict(self.UI_DEFAULTS)
        raw = self.dh.store.get_meta("ui_config")
        if raw:
            try:
                cfg.update(json.loads(raw))
            except ValueError:
                pass
        return self._ui_resolved(cfg)

    def _ui_resolved(self, cfg):
        """把背景预设解析成 CSS 变量——前端只 dumb-apply，不做任何判断。"""
        bg = self.UI_BACKGROUNDS.get(cfg.get("background"),
                                     self.UI_BACKGROUNDS["deepspace"])
        out = dict(cfg)
        out["vars"] = dict(bg["vars"])
        out["bg_name"] = bg["name"]
        return out

    def set_ui(self, patch):
        """应用一次 UI 修改：白名单校验 + 钳制 + meta 落盘。返回解析后的全量配置。

        全程持 store.lock：调用方有两个——POST /api/ui handler（HTTP 线程）
        和 langgraph 工具循环（LLM 线程，锁外跑）——都没持锁，而这里写
        meta + commit，锁外 commit 会把聊天线程在途的部分事务提前提交
        （子代理审查 P2-2）。"""
        with self.dh.store.lock:
            cfg = self.ui_config()
            cfg.pop("vars", None)
            cfg.pop("bg_name", None)
            av = patch.get("avatar_emoji")
            if av is not None:
                av = str(av).strip()
                if av and len(av) <= 8:
                    cfg["avatar_emoji"] = av       # 单个 emoji/字符，防塞一整段话
            sv = patch.get("avatar_svg")
            if sv is not None:                     # LLM 手绘头像：消毒后入库
                if not str(sv).strip():
                    cfg["avatar_svg"] = ""         # 空串 = 显式摘脸（回字符脸）
                else:
                    clean = sanitize_avatar_svg(str(sv))
                    if not clean:
                        # 画坏/超限：抛错让 run_tool 诚实回话——旧脸不动
                        # （不悄悄清空现有头像，审查 P2-7）
                        raise ValueError("SVG 画坏或超限（>6KB），旧脸未动")
                    cfg["avatar_svg"] = clean
            if patch.get("background") in self.UI_BACKGROUNDS:
                cfg["background"] = patch["background"]
            if patch.get("avatar_img") is not None:
                cfg["avatar_img"] = 1 if patch["avatar_img"] else 0   # 纯开关
            for k in ("mood_glow", "star_density"):
                if patch.get(k) is not None:
                    try:
                        cfg[k] = float(max(0.0, min(1.0, float(patch[k]))))
                    except (TypeError, ValueError):
                        pass
            self.dh.store.set_meta("ui_config", json.dumps(cfg, ensure_ascii=False))
            self.dh.store.commit()
            return self._ui_resolved(cfg)

    # ------------------------------------------------ 用户上传头像
    # 前端把图片画进 canvas（居中裁方 + 512×512）统一重编码成 JPEG dataURL
    # 再上传——服务端因此只收一种格式：EXIF（含 GPS）在 canvas 重编码时剥掉，
    # 体积有界，圆框裁出来刚好是脸。上传成功 = 库旁 avatar.jpg 替换 +
    # avatar_img 开关置 1（走 set_ui 通道，桌面/网页下一拍全端生效）。
    AVATAR_MAX_BYTES = 2 * 1024 * 1024   # 解码后 JPEG 上限（512²@0.88 远用不到，防御裸客户端）
    AVATAR_DATAURL_RE = re.compile(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)\Z", re.S)

    def avatar_path(self):
        """用户上传的头像位置：记忆库旁边（data/avatar.jpg）——
        用户本地文件不进 git；没有就用 web/static/avatar.jpg 出厂默认。"""
        return os.path.join(os.path.dirname(os.path.abspath(self.store_path)),
                            "avatar.jpg")

    def set_avatar(self, data_url):
        """用户点「换头像」上传一张图（JPEG dataURL）。失败时现有文件一字节不动。"""
        m = self.AVATAR_DATAURL_RE.fullmatch(data_url or "")
        if not m:
            return {"ok": False, "error": "bad-format"}
        try:
            raw = base64.b64decode(m.group(1))
        except (ValueError, TypeError):
            return {"ok": False, "error": "bad-format"}
        if not raw.startswith(b"\xff\xd8\xff"):        # 真 JPEG 才收（魔数，不信 header）
            return {"ok": False, "error": "bad-format"}
        if len(raw) > self.AVATAR_MAX_BYTES:
            return {"ok": False, "error": "too-large"}
        path = self.avatar_path()
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)          # 原子替换：写一半断电也不会留半张脸
        except OSError as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return {"ok": False, "error": "io-error:%s" % exc}
        self.set_ui({"avatar_img": 1})     # 开关持久化（自带锁与 commit）
        return {"ok": True}

    # ------------------------------------------------ 用户克隆音色（zero-shot）
    # CosyVoice3 支持零样本克隆：一段 5~15s 参考音频 + 它的逐字文字稿 ->
    # add_zero_shot_spk 编码成新音色槽，九个语气槽从它派生（tts_mac 的
    # use_reference）。参考音落 data/voice_ref.wav（本地文件不进 git），
    # 文字稿进 meta（克隆协议必须知道音频说了什么）。帧纪律同头像：
    # 上传是用户动作，LLM 没有任何能改音色的工具。
    VOICE_REF_HEADER = "You are a helpful assistant.<|endofprompt|>"  # 与 tts_mac.PROMPT_TEXT 同模板
    VOICE_REF_MAX_BYTES = 8 * 1024 * 1024
    VOICE_REF_DATAURL_RE = re.compile(r"data:audio/wav;base64,([A-Za-z0-9+/=]+)\Z", re.S)

    def voice_ref_path(self):
        """参考音位置：记忆库旁边（data/voice_ref.wav）。"""
        return os.path.join(os.path.dirname(os.path.abspath(self.store_path)),
                            "voice_ref.wav")

    def voice_ref_meta(self):
        raw = self.dh.store.get_meta("voice_ref")
        try:
            m = json.loads(raw or "{}")
        except ValueError:
            m = {}
        return {"on": 1 if m.get("on") else 0,
                "transcript": str(m.get("transcript") or "")}

    def set_voice_ref(self, payload):
        """保存/启用/停用用户克隆音色。三种用法：
        {data, transcript} 上传并启用；{on:0} 切回默认（文件保留）；
        {on:1} 重新启用（文件还在时零成本）。失败时现有文件一字节不动。"""
        meta = self.voice_ref_meta()
        if "on" in payload and not payload.get("data"):
            want = 1 if payload["on"] else 0
            if want and not os.path.isfile(self.voice_ref_path()):
                return {"ok": False, "error": "no-reference"}
            with self.dh.store.lock:
                self.dh.store.set_meta("voice_ref", json.dumps(
                    dict(meta, on=want), ensure_ascii=False))
                self.dh.store.commit()
            self._apply_voice_ref()
            return {"ok": True, "on": want}
        transcript = str(payload.get("transcript") or "").strip()
        if not (1 <= len(transcript) <= 120):
            return {"ok": False, "error": "transcript"}    # 克隆必须知道音频说了什么
        m = self.VOICE_REF_DATAURL_RE.fullmatch(str(payload.get("data") or ""))
        if not m:
            return {"ok": False, "error": "bad-format"}    # 前端统一编码成 wav
        try:
            raw = base64.b64decode(m.group(1))
        except (ValueError, TypeError):
            return {"ok": False, "error": "bad-format"}
        if not raw.startswith(b"RIFF"):
            return {"ok": False, "error": "bad-format"}    # 真 wav 才收（魔数）
        if len(raw) > self.VOICE_REF_MAX_BYTES:
            return {"ok": False, "error": "too-large"}
        try:
            import io as _io
            import soundfile as _sf
            info = _sf.info(_io.BytesIO(raw))
        except Exception:                                  # noqa: BLE001
            return {"ok": False, "error": "bad-audio"}
        if not (3.0 <= info.duration <= 25.0):
            return {"ok": False, "error": "bad-duration"}  # 太短克隆不像，太长无益
        path = self.voice_ref_path()
        tmp = path + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)          # 原子替换：写一半断电也不留半个音色
        except OSError as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            return {"ok": False, "error": "io-error:%s" % exc}
        with self.dh.store.lock:
            self.dh.store.set_meta("voice_ref", json.dumps(
                {"on": 1, "transcript": transcript}, ensure_ascii=False))
            self.dh.store.commit()
        self._apply_voice_ref()
        return {"ok": True, "on": 1}

    def _apply_voice_ref(self):
        """把 meta 里的音色决定应用到已加载的 TTS（没加载就等加载时应用）。
        失败保持默认音色并打印——绝不让音色问题挡住说话。"""
        meta = self.voice_ref_meta()       # 先读 meta（store.lock），再碰 _tts_lock
        with self._tts_lock:
            tts = self._tts if self._tts_state == "ready" else None
        if tts is None or not hasattr(tts, "use_reference"):
            return                         # Windows 版 tts.py 没有克隆口，跳过
        try:
            if meta["on"]:
                tts.use_reference(self.VOICE_REF_HEADER + meta["transcript"],
                                  self.voice_ref_path())
            else:
                tts.use_default()
        except Exception as exc:           # noqa: BLE001
            print("      [音色应用失败，保持默认：%s]" % str(exc)[:120])

    # ------------------------------------------------ 对话主流程
    # ------------------------------------------------ 独立个体（质疑与确认）
    # 裁决词表：确认与否认都必须**整句匹配**（fullmatch）。教训两次：
    #   1) search("是的?") 命中谎言句里的「电话**是**」，挑战被同句秒确认；
    #   2) search("不改|不要改|别改") 命中转述句「他这人就是不改脾气，我劝了
    #      好几次了」——一条毫不相关的闲聊把挂起的分歧否掉了（2026-11-16
    #      探针 p5 实测）。裁决是**对补语**，不是话题，句里出现这几个字
    #      什么都不能证明。
    _CONFIRM_RE = re.compile(
        r"[，,。！!～～\s]*(确定|确认|没错|是的|对[的。！!]?|嗯+|真的|就这样|"
        r"就改|改吧|改成这个|以你说的为准)[的。！!～～\s]*")
    _DENY_RE = re.compile(
        r"[，,。！!～～\s]*(不改|不要改|别改|不用改|算了|不用了?|就按你的|"
        r"按你记得的来?|按你的来)[的。！!～～\s]*")
    # 分歧存续期：超过这么久没裁决就自动作废（新说法转 rejected）
    CHALLENGE_TTL = 600.0

    def _challenge_confirm(self, text):
        """挂起的记忆分歧裁决（写入层挑战的收尾，独立个体机制一）：
        用户说「确定」→ 新值转正；说「不改/算了」→ 旧值保持、新行封存；
        10 分钟没确认 → 过期作废。都不是 → None（本轮照常聊）。
        每次调用都顺手清一遍过期的挂起（不论本轮说了什么）。"""
        now = time.time()
        pends = self.dh.store.challenge_pendings()
        if not pends:
            return None
        # 过期清理：不清理的话 10 分钟后它还挂着，用户随口一句回答别人的
        # 「是的」就能把一条早该作废的谎话确认成真值（2026-11-16 探针 p5
        # 实测：60-600 秒空窗期说「确定」，active 变成谎话）。
        alive = []
        for p in pends:
            if now - float(p.get("t") or 0) > self.CHALLENGE_TTL:
                self.dh.store.challenge_resolve(False, new_id=p.get("new"))
            else:
                alive.append(p)
        if not alive:
            return None
        target = alive[-1]                   # 最近挂起的那条
        body = (text or "").strip()
        # 确认：整句短确认。用 search 匹配「是的?」会命中谎言句里的「电话是」，
        # 挑战被同句秒确认、骗局当场生效（2026-11-15 实测抓到）。
        if self._CONFIRM_RE.fullmatch(body):
            out = self.dh.store.challenge_resolve(True, new_id=target.get("new"))
            if out:
                old = self.dh.store.fact_row(target["old"])
                self.dh.retract_v2_obs(old["src_obs"], time.time())
                return dict(role="xiaoxing",
                            text="好，改了：%s的%s是%s。" % (out["entity"],
                                 out["predicate"], out["new"]),
                            mood=mood_snapshot(self.dh), flags=[], sources=[],
                            used_memory=True, stale=False, cited=[], late=False,
                            user_oid=None, reply_oid=None,
                            corrected=dict(changed=True), t=time.time())
            return None
        # 否认：同样整句匹配——「不改脾气」这种转述句里的字面命中把它误判过
        if self._DENY_RE.fullmatch(body):
            out = self.dh.store.challenge_resolve(False, new_id=target.get("new"))
            if out:
                rejected = self.dh.store.fact_row(target["new"])
                self.dh.retract_v2_obs(rejected["src_obs"], time.time())
            left = len(alive) - 1
            tail = "还有 %d 条待确认，回头一起说。" % left if left else ""
            return dict(role="xiaoxing",
                        text=("好，那这条我不动——先按我记得的来。" if out is None
                              else "好，那%s的%s还是%s，你说的「%s」我不算了。"
                              % (out["entity"], out["predicate"],
                                 out["old"], out["new"])) + tail,
                        mood=mood_snapshot(self.dh), flags=[], sources=[],
                        used_memory=True, stale=False, cited=[], late=False,
                        user_oid=None, reply_oid=None, t=time.time())
        return None                          # 没确认也没否认：本轮照常聊

    def _divergence_note(self):
        """慢路径系统提示词的【记忆分歧】段（独立个体机制一收尾）：写入层
        挂起挑战时，模型必须知道「这话存疑」——这条回复里向用户确认，而不是
        照单全收。

        窗口 = 分歧的整段存续期（CHALLENGE_TTL），不再是 60 秒。早先只给
        60 秒，60-600 秒之间模型完全不知道有分歧而挑战还活着：这期间用户
        随口一句「是的」（哪怕是回答另一个问题）就把谎话确认成真值了
        （2026-11-16 探针 p5 实测）。现在的纪律是：分歧没裁决 → 提示词里
        一直有它；裁决或过期 → 立刻消失。

        返回 "" 表示没有分歧（绝不返回 None，调用方直接 += ）。"""
        now = time.time()
        notes = []
        for ch in self.dh.store.challenge_pendings():
            if now - float(ch.get("t") or 0) >= self.CHALLENGE_TTL:
                continue                     # 过期的由 _challenge_confirm 收
            orow = self.dh.store.con.execute(
                "SELECT entity,predicate,value FROM fact WHERE fact_id=?",
                (ch["old"],)).fetchone()
            if orow is None:
                continue
            notes.append("你记得%s的%s是%s" % (orow["entity"], orow["predicate"],
                                            orow["value"]))
        if not notes:
            return ""
        return ("\n【记忆分歧】用户刚才的说法与你的记忆冲突（%s）。"
                "不要照单全收——这条回复里向他确认；他说了「确定」你才改，"
                "他自己也会看到这个确认流程。" % "；".join(notes))

    # ------------------------------------------------ 微信式语音条
    # ------------------------------------------------ 微信式语音条
    # 工具声明与 langgraph 循环在 web/tools.py + web/tool_agent.py
    # （2026-11-23 用户裁决拆分：工具表 @tool 装饰器单源，本类只留闸门
    # 与宿主接线）。VOICE_REQ_RE 只在工具不可用（网关不支持 function
    # calling）时作降级触发器。
    VOICE_REQ_RE = re.compile(
        r"(发[一条]?语音|语音条|语音说说|说给我听|说给wo听|读出来|念出来|用说的|说成语音|想听你说话|想听你说)")
    # 反向触发：用户明确要看文字。模型拿到 send_voice 工具后会自己判断
    # 「应景」，但判断不了「用户上一句刚说了想看文字」这种上下文（实测
    # 2026-11-21：「我想看你文字的自我介绍」它照样发语音条）——文字请求
    # 必须在闸门层压过模型的工具意愿。
    TEXT_REQ_RE = re.compile(
        r"(看文字|文字版|打字|发文字|用(文字|打的|字)|别(发)?语音|不要语音|"
        r"文字介绍|文字自我介绍|写字|文字回复)")

    @property
    def VOICE_TOOLS(self):
        # 优先进程级单例（真跑过的 schema）；单例没建时直接从 tools.py
        # 出声明（测试/降级态也能断言工具表）。
        if tool_agent.TOOL_AGENT is not None:
            return tool_agent.TOOL_AGENT.tools
        from .tools import to_openai_tools
        return to_openai_tools()

    @property
    def VOICE_TOOL_NOTE(self):
        return TOOL_NOTE

    def _agent_app(self):
        """惰性构造 ToolAgent（编译一次；网关不支持 tools 即永久降级）。"""
        if getattr(self, "_agent_failed", False):
            return None
        if tool_agent.TOOL_AGENT is None:
            try:
                ctx = ToolContext(related_for=self.related_for,
                                  set_ui=self.set_ui,
                                  look_camera=self._look_camera)
                tool_agent.TOOL_AGENT = ToolAgent(self.llm, ctx, probe=True)
            except Exception as exc:           # noqa: BLE001
                self._agent_failed = True
                self._agent_error = str(exc)[:200]
                return None
        return tool_agent.TOOL_AGENT

    def _run_voice_agent(self, messages):
        """跑 langgraph 工具循环。返回 (最终文本, 待合成的语音请求列表)。

        语音不在循环里合成——send_voice 只登记 (content, tone)，真正的合成
        放在工具循环结束后，以便包含摄像头等后续感知。

        网关不支持 tools / 图编译失败 / 循环异常 -> 纯文本回退（语音降级为
        关键词触发）。"""
        app = self._agent_app()
        if app is None:
            return ((self.llm.chat(messages[0]["content"],
                                   messages[-1]["content"]) or "").strip()), []
        return app.run(messages)

    def _send_pending_voice(self, pending):
        """把 send_voice 排队的语音按当前 PAD 合成（appraisal 已落定之后调用）。

        tone 优先级：模型显式指定的 > 由当前 PAD 推的。模型显式指定时仍然
        用它，因为「嘴上说没事、声音在抖」这类反讽是它该有的表达自由。"""
        from voice import tone as tone_mod
        if not pending:
            return None
        item = pending[-1]                 # 一轮里只发最后一条，多余的丢弃
        content = item.get("content") or ""
        if not content:
            return None
        sp = self.dh.affect.outlets()["speech"]
        name = tone_mod.normalize(item.get("tone") or "")
        if name == "neutral" and not item.get("tone"):
            name = tone_mod.pick_tone(self.dh.affect.state)
        res = self.speak(content, rate=sp["rate"], pitch=sp["pitch"],
                         energy=sp["energy"], tone=name)
        if "voice" not in res:
            return None
        out = dict(res["voice"])
        out["tone"] = name
        out["content"] = content
        self._cache_voice(out, content)    # 进回听缓存（内存）
        return out

    def _bg_voice(self, pending):
        """后台合成语音条（不挡回话，2026-11-15 用户报「生成语音太慢」）。
        合成完自己写回听缓存 + 经历层 told + commit——前端的对账回填
        （state.last_told 对账）会自动把语音条补画到聊天窗。
        失败降级（审查风险 8）：纯语音回合屏幕上没有文字、文字 told 也
        没落——合成失败时把要说的内容降级落一条 text told，对账回填会
        把它补画出来（失败可见，不蒸发）。"""
        voice = None
        try:
            voice = self._send_pending_voice(pending)
        except Exception as exc:             # noqa: BLE001
            print("      [后台语音合成失败：%s]" % str(exc)[:120])
        if not voice:
            content = ((pending[0].get("content") or "") if pending else "")
            if content:
                try:
                    with self.dh.store.lock:
                        self.dh.store.add_obs(
                            time.time(), "told", "text",
                            "（语音没发出来）" + content[:80],
                            source="小星", rel=1, seg_bnd=0.0)
                        self.dh.store.commit()
                except Exception:            # noqa: BLE001
                    pass
            return
        now = time.time()
        with self.dh.store.lock:
            self.dh.store.add_obs(now, "told", "voice",
                                  "语音条 %.0f″[%s]：%s"
                                  % (voice["seconds"], voice.get("id", ""),
                                     (voice.get("content") or "")[:60]),
                                  source="小星", rel=1, seg_bnd=0.0)
            self.dh.store.commit()

    VOICE_CACHE_TTL = 1 * 3600      # 回听缓存 1 小时，Redis 到期自动弹出清掉

    def _voice_redis_connect(self):
        """惰性连 Redis（用户本机常驻的 127.0.0.1:6379）；连不上就退回内存。"""
        try:
            import redis as _redis
            r = _redis.Redis(
                host=os.environ.get("REDIS_HOST", "127.0.0.1"),
                port=int(os.environ.get("REDIS_PORT", "6379")), db=0,
                socket_connect_timeout=0.5, socket_timeout=2,
                decode_responses=True)
            if r.ping():
                self._voice_redis = r
                print("      [语音回听缓存：Redis ✓]")
        except Exception as exc:             # noqa: BLE001
            print("      [语音回听缓存：Redis 不可用，退回进程内存（%s）]" % str(exc)[:60])
            self._voice_redis = None

    def _cache_voice(self, voice, content):
        """聊天语音进回听缓存：分配 id（写进经历层摘要，刷新/重启后的死气泡
        凭它复活）。优先 Redis（TTL 1h），不可用退回进程内存（挤最老）。"""
        vid = uuid.uuid4().hex[:8]
        voice["id"] = vid
        payload = json.dumps(dict(data=voice["data"], seconds=voice["seconds"],
                                  content=content, t=time.time()),
                             ensure_ascii=False)
        placed = False
        try:
            if self._voice_redis is None:
                self._voice_redis_connect()
            if self._voice_redis is not None:
                self._voice_redis.setex("voice_cache:" + vid,
                                        self.VOICE_CACHE_TTL, payload)
                placed = True
        except Exception:                    # noqa: BLE001
            self._voice_redis = None         # 连接死了：下次惰性重连
        if not placed:
            self._voice_mem[vid] = payload
            while len(self._voice_mem) > 24:
                self._voice_mem.popitem(last=False)
        return vid

    def get_voice_cache(self, vid):
        vid = str(vid or "")
        payload = None
        try:
            if self._voice_redis is None:
                self._voice_redis_connect()
            if self._voice_redis is not None:
                payload = self._voice_redis.get("voice_cache:" + vid)
        except Exception:                    # noqa: BLE001
            self._voice_redis = None
        if not payload:
            payload = self._voice_mem.get(vid)
        if not payload:
            return dict(error="not-found")
        v = json.loads(payload)
        return dict(voice=dict(data=v["data"], seconds=v["seconds"]),
                    content=v["content"])

    def _last_reply_text(self):
        with self.dh.store.lock:
            row = self.dh.store.con.execute(
                "SELECT payload FROM obs WHERE kind='told' AND channel='text' "
                "AND source='小星' ORDER BY obs_id DESC LIMIT 1").fetchone()
        return row["payload"] if row else None

    def _voice_reply(self, text, t, hear_out):
        """语音条回复：说的内容 = 句子去掉触发词的剩余话题（LLM 组织成口语，
        没配 Key 就直接念）；没话题就念小星最近一条回复。经历入记忆。"""
        topic = self.VOICE_REQ_RE.sub("", text)
        topic = re.sub(r"^[，,。！!？?\s]+|[，,。！!？?\s]+$", "", topic)
        content = None
        if topic and self.llm.configured():
            try:
                content = (self.llm.chat(
                    "把下面的内容用一两句口语说出来，像在发微信语音，不要任何格式：",
                    topic) or "").strip()
            except Exception:                      # noqa: BLE001
                content = None
        if not content:
            content = topic or self._last_reply_text() or "我还没说什么呢。"
        from voice import tone as tone_mod
        sp = self.dh.affect.outlets()["speech"]
        tone_name = tone_mod.pick_tone(self.dh.affect.state)
        res = self.speak(content, rate=sp["rate"], pitch=sp["pitch"],
                         energy=sp["energy"], tone=tone_name)
        if "voice" in res:
            self._cache_voice(res["voice"], content)   # 进回听缓存（内存）
        now = time.time()
        reply_oid = voice_oid = None
        text_visible = "voice" not in res   # 纯语音条回合：文字不上屏不落 told
        with self.dh.store.lock:
            if text_visible:
                reply_oid = self._ensure_heard(
                    self.dh.hear(content, speaker="小星", t=now),
                    content, "小星", now)["obs_ids"][0]
            snap = mood_snapshot(self.dh)
            if "voice" in res:
                # 「发过语音」作为经历写入记忆（只记摘要，音频零留存；
                # id 标记供刷新后的死气泡从内存缓存复活）。语音 told 的
                # content 就是这条的记忆本体——文字不再单独落一行
                voice_oid = self.dh.store.add_obs(now, "told", "voice",
                                      "语音条 %.0f″[%s]：%s" % (res["voice"]["seconds"],
                                                               res["voice"].get("id", ""),
                                                           content[:60]),
                                      source="小星", rel=1, seg_bnd=0.0)
                self.dh.store.commit()
        uoid = ((hear_out or {}).get("obs_ids") or [None])[0]
        if "voice" not in res:
            rec2 = dict(role="xiaoxing", text="（语音不可用：%s）文字版：%s"
                        % (res.get("message", ""), content), mood=snap,
                        flags=[], sources=[], used_memory=True, stale=False,
                        cited=[], offline=not self.llm.configured(), late=False,
                        user_oid=uoid, reply_oid=reply_oid, voice_oid=voice_oid,
                        text_visible=True, t=time.time())
        else:
            rec2 = dict(role="xiaoxing", text=content, mood=snap, flags=[],
                        sources=[], used_memory=True, stale=False, cited=[],
                        offline=not self.llm.configured(), late=False,
                        user_oid=uoid, reply_oid=reply_oid, voice_oid=voice_oid,
                        text_visible=text_visible,
                        voice=self._voice_stub(res["voice"]), t=time.time())
        self.history.extend([dict(role="user", text=text, t=0), rec2])
        self._trim_history()
        return rec2

    # ------------------------------------------------ 动态记忆修正（聊天流内）
    # 修正信号词：一句话以这些开头，且上一轮回复引用过某条事实 -> 视为修正
    # （「我/你」可作前缀：「我记错了，不对，…」）
    CORRECT_LEAD_RE = re.compile(
        r"^(?:[我你咱])?(不对|错了|说错了?|记错了?|不是这[样个]?|不是的?|"
        r"应该[是说]?|其实是?|好像是?|变成|换成|改成|现在是?|就是|是)"
        r"[，,。！!：:、\s]*")
    CORRECT_TAIL_RE = re.compile(r"[呀呢啦哦嘛了。！!？?]+$")

    def _dynamic_correction(self, text, hear_out=None):
        """动态记忆修正。两条路：

        关系路（无需锚）：这句带修正信号且 hear 刚写出/撤换了关系——
        「不对，小王是小李的弟弟」-> hear 已写 关系.弟弟 并把冲突的
        哥哥撤回，这里只负责确认回复。
        值路（需锚）：上一轮回复引用过一条事实 + 修正信号 -> 新值必须
        是这句话里逐字出现的连续片段（G3 的口语版：长数字/引号/短尾），
        LLM 只能指认不能发明。
        返回 dict(reply, fact_id, changed) 或 None（不是修正，走常规流）。
        """
        if not self.CORRECT_LEAD_RE.match(text):
            return None
        # 关系路：本轮 hear 已写关系事实（冲突旧关系已自动撤回）
        rel_facts = (hear_out.get("relation_facts") or []) if hear_out else []
        if rel_facts:
            lines = []
            for f in rel_facts:
                ent, pred = f["key"].split("|", 1)
                lines.append("%s的%s是%s" % (ent, pred.split(".", 1)[1],
                                             f["value"]))
            old = (hear_out.get("relations_retracted") or [])
            note = "".join("（原来记的「%s」已撤回）" % w for w, _ in old)
            return dict(reply="改好了：" + "；".join(lines) + note + "。",
                        fact_id=rel_facts[0]["fact_id"], changed=True)
        # 值路：锚定上一轮引用的那条
        if len(self.last_cited) != 1:
            return None                     # 没锚或多锚（多值）先不猜
        fid = self.last_cited[0]
        fact = self.dh.store.fact_row(fid)
        if fact is None or fact["status"] != "active":
            return None
        body = text
        for _ in range(3):                  # 「不对，其实是…」剥到内容为止
            m = self.CORRECT_LEAD_RE.match(body)
            if not m:
                break
            body = body[m.end():]
        body = self.CORRECT_TAIL_RE.sub("", body).strip()
        if not body:
            return None
        # 主体一致性：修正句点名的实体若与锚定事实的主体不同，说明这句
        # 不是在否定锚（「不对，老王的电话是X」≠ 老王老婆的病情）——
        # hear 已按陈述句正常记下，这里放行走常规流，绝不错写锚定事实
        mentioned = {e[2] for e in self.dh.ex.find_entities(body)}
        if mentioned and fact["entity"] not in mentioned:
            return None
        m = re.search(r"\d{5,}", body)      # 长数字（电话/QQ/学号…）
        if m:
            val = m.group(0)
        else:
            m = re.search(r"[「「『]([^」」』]+)[」」』]", body)
            if m:
                val = m.group(1)
            else:
                # 剥掉「主体的谓词是」这层壳再当值：不说这句，「小李的职务
                # 是处长」会被整句当成值，确认后回「小李的职务是小李的职务
                # 是处长」（2026-11-16 探针 p9 实测）。锚点已给了 entity/
                # predicate，句子里重复一遍是口语常态，不是值的一部分。
                val = re.sub(r"^[^，,。；;]{1,16}(?:的|是)[^，,。；;]{0,16}"
                             r"(?:是|为|叫|变成|改成)\s*", "", body).strip()
                if not (1 <= len(val) <= 20):
                    val = body if 1 <= len(body) <= 20 else None
        if not val:
            return None
        if val == fact["value"]:
            return dict(reply="这我本来就这么记的：%s的%s是%s。"
                              % (fact["entity"], fact["predicate"], val),
                        fact_id=fid, changed=False)
        # 独立个体机制一（2026-11-15 用户裁决「不需要无条件相信我」）：
        # 根深蒂固的信念被推翻 → 写入层已在 hear 时挂起挑战（challenged 行
        # + meta），这里沿用质疑话术、不再重复落行；非根深蒂固照旧直接改。
        pend = self.dh.store.challenge_pending(fact["entity"], fact["predicate"])
        if pend and pend.get("old") == fid:
            # hear 已在本轮挂起挑战（挂起行的主体/谓词就是锚定那条），
            # 这里只出质疑话术，不重复落行。
            return dict(reply="等一下——我记得%s的%s是%s，跟你说的「%s」对不上。"
                              "确定要改吗？你说「确定」我就改。"
                              % (fact["entity"], fact["predicate"],
                                 fact["value"], val),
                        fact_id=fid, changed=False, doubt=True)
        # 质疑门在**写入层**，不在 correct()：correct() 是前端修正面板的
        # 原语（用户明说要改，force_new=True 是对的），对话里的一句话改口
        # 必须过同一个门（2026-11-16 审查发现 3/4：面板绕过 + 无主语修正
        # 绕过）。锚点已经给出 entity/predicate，句子里没主语也能落行。
        now_c = time.time()
        with self.dh.store.lock:
            cobs = self.dh.store.add_obs(
                now_c, "text", "correct",
                "【修正记忆】%s的%s是%s（原记：%s）" % (fact["entity"],
                                                    fact["predicate"], val,
                                                    fact["value"]),
                source="用户", rel=1, seg_bnd=0.0)
            origins = (hear_out or {}).get("obs_ids") or []
            if origins:
                self.dh.store.set_meta(f"correction_source:{cobs}", origins[0])
            nfid, action = self.dh.store.write_fact(
                fact["entity"], fact["predicate"], val, now_c, cobs,
                rel=1, conf=0.95, challenge_ok=True)
            self.dh.store.commit()
        pend = self.dh.store.challenge_pending(fact["entity"], fact["predicate"])
        if action == "challenged" or (pend and pend.get("old") == fid):
            return dict(reply="等一下——我记得%s的%s是%s，跟你说的「%s」对不上。"
                              "确定要改吗？你说「确定」我就改。"
                              % (fact["entity"], fact["predicate"],
                                 fact["value"], val),
                        fact_id=fid, changed=False, doubt=True)
        if nfid != fid and action != "confirm_old":
            self.dh.retract_v2_obs(fact["src_obs"], now_c)
        return dict(reply="改好了：%s的%s是%s。原来是%s，已经记成新的了。"
                          % (fact["entity"], fact["predicate"], val,
                             fact["value"]),
                    fact_id=fid, changed=True)

    # ------------------------------------------------ 本人改口协议（聊天流内）
    # 用户亲口的撤回/改口/自陈身份是一等公民的记忆操作（2026-11 改口协议，
    # 类问题根治——「主人/主任」案例的三连环缺口）。两阶段：
    #   phase1（锁内）：L0 正则直接能落地的（锚在历史原话里）当场执行；
    #   phase2（锁外 LLM 指认 + 锁内落库）：锚解不出时才花这一次调用，
    #   LLM 只指认词与原话片段，执行仍是确定性的（与「LLM 只指认」同纪律）。
    # 值路 _dynamic_correction 优先级永远更高：有 last_cited 锚的修正走它，
    # 协议只在 corr is None 时被调用，两不相抢。
    def _retraction_phase1(self, text, hear_out, t):
        """锁内：L0 触发 + 确定性执行。返回 None（非改口）或 dict。"""
        from dh.extract.rules import (detect_retractions, detect_self_role_claim,
                                      RetractionHit)
        hit = detect_retractions(text)
        claim = detect_self_role_claim(text)
        if hit is None and claim is None:
            return None
        if hit is None:
            hit = RetractionHit(new_value=claim["role"], verb="自陈")
        elif claim is not None and not hit.new_value:
            hit.new_value = claim["role"]       # t5 形态：撤回与新主张同句
        dh = self.dh
        obs_ids = (hear_out or {}).get("obs_ids") or []
        obs_id = obs_ids[0] if obs_ids else None
        with dh.store.lock:
            if obs_id is None:
                # 问句跳过 writer 时 _ensure_heard 已补过；再兜一道——
                # 改口事实必须有 src_obs 可挂（fact.src_obs NOT NULL）
                obs_id = dh.store.add_obs(t, "told", "text", text,
                                          source="用户", rel=1, seg_bnd=0.0)
            out = dh.writer.apply_correction("用户", hit, t, text, obs_id)
        return dict(hit=hit, out=out, obs_id=obs_id, needs_llm=(
            not out["grounded"] and self.llm.configured()))

    def _retraction_finish(self, text, phase1, t):
        """锁外 LLM 指认 + 锁内落库（phase1 needs_llm 时调用）。"""
        from dh.extract.llm import build_retraction_prompt, parse_retraction
        dh = self.dh
        obs_id = phase1.get("obs_id")
        quotes = [r["payload"] for r in dh.store.con.execute(
            "SELECT payload FROM obs WHERE source='用户' AND obs_id != ? "
            "ORDER BY t DESC LIMIT ?",
            (obs_id or -1, config.RETRACT_CONTEXT_OBS_K)).fetchall()]
        system, user = build_retraction_prompt(text, quotes)
        try:
            raw = self.llm.chat(system, user, temperature=0, max_tokens=300)
        except Exception:                        # noqa: BLE001
            return phase1                        # 指认失败退回 phase1 结果
        hit = parse_retraction(raw, text)
        if hit is None:
            return phase1
        with dh.store.lock:
            out = dh.writer.apply_correction("用户", hit, t, text, obs_id)
        return dict(hit=hit, out=out, needs_llm=False)

    def _retraction_reply(self, out):
        """确认回复（沿用动态修正的句式；只写成了才回，写不成不吞话）。"""
        lines = []
        for r in out["retracted"]:
            ent, pred = r["entity"], r["predicate"].split(".", 1)[-1]
            lines.append("原来记的「%s·%s」已撤回" % (ent, pred))
        for w in out["written"]:
            ent, pred = w["entity"], w["predicate"].split(".", 1)[-1]
            lines.append("现在记着：你是我的%s" % pred)
        return "改好了：" + "；".join(lines) + "。" if lines else None

    def _assess_event(self, text, vision):
        return assess_event(
            self.dh, lambda system, event: self.llm.chat(
                system, event, temperature=0.1, max_tokens=2000, timeout=12),
            text, vision)

    def on_chat(self, text, image=None):
        """一轮对话。image 是用户发来的图片（data URI）——先看、作为
        rel=0 亲眼经历入记忆，再带着「看到了什么」进对话。

        纪律：store.lock 只锁记忆读写——LLM 在锁外飞，用户随时插话：
        插话立刻进入下一轮；被插断的那句答完会带 late 标记回来，
        打断现场写进经历层 obs（时光回溯的锚，可续、可被游移提起）。"""
        routes = []
        token = _camera_routes.set(routes)
        original_token = _camera_original.set(text)
        try:
            return self._chat_turn(text, image, routes)
        finally:
            _camera_original.reset(original_token)
            _camera_routes.reset(token)

    def _chat_turn(self, text, image, routes):
        dh = self.dh
        reaction = None
        image_file = None
        vision_desc = None
        vision_err = None
        if image:
            image_file, vision_desc, vision_err = self._see_image(image)
        with dh.store.lock:
            self.last_activity = time.time()
            self.last_user_text = text
            t = time.time()
            self._chat_epoch += 1
            my_epoch = self._chat_epoch
            # 插话检测：上一轮 LLM 还在飞 -> 打断现场入经历层
            if self._inflight_epoch is not None and self._inflight_question:
                dh.store.add_obs(
                    t, "infer", "meta",
                    "用户在「%s」还没答完时插了话：%s" % (
                        self._inflight_question[:24], text[:24]),
                    source="小星", rel=3, seg_bnd=0.0)
            # 1 它先听见：感知/注意/评估/写回（情绪与记忆在此更新）。
            # 会走 LLM 的话先听成「中性」——情绪改由 LLM 按性格的评价驱动
            # （慢路径里 apply_appraisal），词典只在离线/快路径兜底，避免双重计入。
            # 带图片的消息必须走慢路径（点查「看不见」图）
            has_visual = bool(vision_desc) and self.llm.configured()
            will_llm = has_visual or (self.llm.configured()
                        and (image_file is not None
                             or not self.VOICE_REQ_RE.search(text))
                        and not (dh.qrouter.route(text)
                                 and looks_like_question(text)))
            correcting = False
            if text:
                from dh.extract.rules import detect_retractions
                correcting = bool(self.CORRECT_LEAD_RE.match(text) or detect_retractions(text))
                ho_raw = dh.hear(text, speaker="用户", t=t, correction=correcting,
                                 valence=0.0 if will_llm else None)
                # 效价来源标记当场捕获（审查 P1-2「一句话至多一个效价来源」）：
                # 随本句 hear 返回值走、进本轮局部变量——插话（LLM 飞行窗口内
                # 的第二句 hear）覆盖不了上一句的判定，慢路径 apply_appraisal
                # 经 already_sourced 显式传入；数值本身（三轮审查 F1）传给
                # _ensure_heard，带情绪的问句留底行带上效价
                val_sourced = float(ho_raw.get("valence_sourced") or 0.0)
                hear_out = self._ensure_heard(
                    ho_raw, text, "用户", t,
                    valence=val_sourced if val_sourced else None)
            else:
                hear_out = {"obs_ids": [], "written": [],
                            "relation_facts": [], "relations_retracted": []}
                val_sourced = 0.0
            # 打断安全：用户的话在**听见这一刻**就落盘，不等 LLM 回来。
            # 原实现只在最后 :671 处 commit 一次，LLM 那 3-10 秒里如果用户
            # 又说话了、或者进程被杀，前面这句话就随事务一起没了。
            # commit 很便宜（WAL 一次 fsync 级，实测 ~200µs），值得。
            dh.store.commit()
            if correcting:
                # 完整改口可能已由 hear 直接取代旧值，动态修正拿到的锚已失效。
                for old in dh.store.con.execute(
                        "SELECT src_obs FROM fact WHERE status='superseded' AND valid_to=?", (t,)):
                    dh.retract_v2_obs(old["src_obs"], t)
            # 正则这次抽得可不可信（与 dh/brain/nodes 同一份判据）：
            # trusted 才跳过 LLM 补记，suspect/empty 都要交给 LLM 纠错
            from dh.brain.nodes import _trust
            hear_out["trust"] = _trust(text, dh.qrouter.route(text), dh)
            # 1.35 三观信条收回（「我收回…」「我改主意了…」）——排在改口
            # 协议与修正之前：评审①实测「那句X不算数」会被 _retraction_phase1
            # 先劫走（RETRACT_VERBS 撞车）；信条收回只认「收回/改主意」。
            rec2 = self._creed_retract_reply(text, t, hear_out=hear_out)
            if rec2 is not None:
                self.history.extend([dict(role="user", text=text, t=0), rec2])
                self._trim_history()
                return rec2
            # 1.4 自报家门：登记属主——「老王是我的朋友」这类连线全靠它
            intro_ack = register_owner_if_intro(dh, text)
            # 1.45 独立个体机制一收尾：被质疑的改口，用户确认了才执行
            rec2 = self._challenge_confirm(text)
            if rec2 is not None:
                with dh.store.lock:
                    hear_out2 = self._ensure_heard(
                        dh.hear(rec2["text"], speaker="小星",
                                t=time.time() + 0.01),
                        rec2["text"], "小星", time.time() + 0.01)
                    # reply_oid 回填：前端确定性样式以 oid 为种子——不回填
                    # 的话活渲染拿空串、刷新拿真实 obs_id，同一条消息两副脸
                    rec2["reply_oid"] = ((hear_out2 or {}).get("obs_ids")
                                         or [None])[0]
                    dh.store.commit()       # 确认改口即落盘
                rec2["mood"] = mood_snapshot(dh)
                self.history.extend([dict(role="user", text=text, t=0), rec2])
                self._trim_history()
                return rec2
            # 1.5 动态记忆修正（用锁内的 hear_out 与 last_cited）
            corr = self._dynamic_correction(text, hear_out)
            # 1.6 本人改口协议（值路有锚时 _dynamic_correction 优先）
            retr = self._retraction_phase1(text, hear_out, t)
        if retr is not None and retr.get("needs_llm"):
            retr = self._retraction_finish(text, retr, t)
        if retr and retr["out"]["retracted"] and retr["hit"].whole_sentence:
            # 撤回指令可能复述原句，不能把引文当作一条新的活跃记忆。
            with dh.store.lock:
                dh.retract_v2_obs(hear_out["obs_ids"][0], t)
        reply = None        # 撤回锚未落地时没有回话——先置 None，防 UnboundLocal
        if corr is None and retr is not None and retr["out"]["grounded"]:
            reply = self._retraction_reply(retr["out"])
            # 信条双检（独立终审 R2）：改口落地句尾缀带教学（「我是你的主人，
            # 记住做人要诚实」——实测这句走的就是本分支）不静默蒸发
            creed_hit = self._creed_teach_quiet(text, hear_out)
            if creed_hit is not None:
                reply += "还有，「%s」这句我记进心里了。" % creed_hit["text"]
        if corr is None and retr is not None and reply:
            with dh.store.lock:
                roid = self._ensure_heard(dh.hear(reply, speaker="小星", t=time.time() + 0.01),
                                          reply, "小星",
                                          time.time() + 0.01)["obs_ids"][0]
                snap = mood_snapshot(dh)
                dh.store.commit()
            rec2 = dict(role="xiaoxing", text=reply, mood=snap, flags=[],
                        sources=[], used_memory=True,
                        offline=not self.llm.configured(), stale=False, cited=[],
                        late=False,
                        user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                        reply_oid=roid, t=time.time())
            self.history.extend([dict(role="user", text=text, t=0), rec2])
            self._trim_history()
            return rec2
        if corr is None and intro_ack is not None:
            reply = intro_ack
            # 信条双检（独立终审 R2）：自报家门带教学尾缀（「我是你的主人，
            # 记住做人要诚实」）不能静默蒸发——与 nurture 分支同款拼装
            creed_hit = self._creed_teach_quiet(text, hear_out)
            if creed_hit is not None:
                reply += "还有，「%s」这句我记进心里了。" % creed_hit["text"]
            with dh.store.lock:
                roid = self._ensure_heard(dh.hear(reply, speaker="小星", t=time.time() + 0.01),
                                          reply, "小星",
                                          time.time() + 0.01)["obs_ids"][0]
                snap = mood_snapshot(dh)
                dh.store.commit()
            rec2 = dict(role="xiaoxing", text=reply, mood=snap, flags=[],
                        sources=[], used_memory=True,
                        offline=not self.llm.configured(), stale=False, cited=[],
                        late=False,
                        user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                        reply_oid=roid, t=time.time())
            self.history.extend([dict(role="user", text=text, t=0), rec2])
            self._trim_history()
            return rec2
        # 1.7 教养指令（「你要更活泼一点」）：直接应答 + 证据落层，
        # 性格在下次巩固按归因表渐变生效（不是开关，是教育）
        nurture = (dh.growth.detect_nurture(text)
                   if getattr(dh, "growth", None) else None)
        if corr is None and nurture is not None:
            reply = nurture["ack"]
            # 信条双检（评审① 2.4）：混合句（「你要活泼点，做人也要诚实」）
            # 不能静默丢信条——nurture 回执末尾按同人称口吻拼装一句
            creed_hit = self._creed_teach_quiet(text, hear_out)
            if creed_hit is not None:
                reply += "还有，「%s」这句我记进心里了。" % creed_hit["text"]
            with dh.store.lock:
                dh.growth.record_nurture(
                    {nurture["trait"]: float(nurture["direction"])}, time.time())
                roid = self._ensure_heard(dh.hear(reply, speaker="小星", t=time.time() + 0.01),
                                          reply, "小星",
                                          time.time() + 0.01)["obs_ids"][0]
                snap = mood_snapshot(dh)
                dh.store.commit()
            rec2 = dict(role="xiaoxing", text=reply, mood=snap, flags=[],
                        sources=[], used_memory=False,
                        offline=not self.llm.configured(), stale=False, cited=[],
                        late=False,
                        user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                        reply_oid=roid, t=time.time())
            self.history.extend([dict(role="user", text=text, t=0), rec2])
            self._trim_history()
            return rec2
        # 1.75 三观信条教学（「记住，做人要诚实」）：郑重收下 + 回执。
        # 事实层已收走的句子（written 非空）让位——同一句话不进两本账
        # （效价同款纪律）；混进 nurture 分支的那份已在上面收过，这里只管
        # nurture 没接住的纯信条句。先判分支再收账：修正句优先（评审①
        # 定序），别出现「收下了却不告诉你」的静默记账。
        creed_hit = None
        if corr is None and nurture is None:
            creed_hit = self._creed_teach_quiet(text, hear_out)
        if creed_hit is not None:
            if creed_hit["source"] == "reported":
                reply = ("听来的道理也是道理，「%s」我记下了——不过这是"
                         "转述的，说起来我会讲清楚来源。" % creed_hit["text"])
            elif creed_hit["action"] == "reteach":
                reply = ("这条你以前教过我——「%s」现在更信了一分（%.2f）。"
                         % (creed_hit["text"], creed_hit["strength"]))
            else:
                reply = ("这条我郑重记下了：「%s」——这是你教我的，我会照着做。"
                         % creed_hit["text"])
            with dh.store.lock:
                roid = self._ensure_heard(dh.hear(reply, speaker="小星", t=time.time() + 0.01),
                                          reply, "小星",
                                          time.time() + 0.01)["obs_ids"][0]
                snap = mood_snapshot(dh)
                dh.store.commit()
            rec2 = dict(role="xiaoxing", text=reply, mood=snap, flags=[],
                        sources=[], used_memory=False,
                        offline=not self.llm.configured(), stale=False, cited=[],
                        late=False,
                        user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                        reply_oid=roid, t=time.time())
            self.history.extend([dict(role="user", text=text, t=0), rec2])
            self._trim_history()
            return rec2
        # 1.6 语音条请求的降级路径：langgraph 工具不可用（网关不支持
        # function calling）时，才退回关键词触发直接合成
        if self.VOICE_REQ_RE.search(text) and self._agent_app() is None:
            return self._voice_reply(text, t, hear_out)
        if corr is not None:
            reply = corr["reply"]
            # 信条双检（独立终审 R2 同根因）：修正句尾缀带信条不静默蒸发
            creed_hit = self._creed_teach_quiet(text, hear_out)
            if creed_hit is not None:
                reply += "还有，「%s」这句我记进心里了。" % creed_hit["text"]
            with dh.store.lock:
                roid = self._ensure_heard(dh.hear(reply, speaker="小星", t=time.time() + 0.01),
                                          reply, "小星",
                                          time.time() + 0.01)["obs_ids"][0]
                snap = mood_snapshot(dh)
                dh.store.commit()           # 修正即落盘
            self.last_cited = []
            rec2 = dict(role="xiaoxing", text=reply, mood=snap,
                        flags=[], sources=[], used_memory=True,
                        offline=not self.llm.configured(), stale=False,
                        cited=[], corrected=dict(fact_id=corr["fact_id"],
                                                 changed=corr["changed"]),
                        doubt=bool(corr.get("doubt")),
                        late=False,
                        user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                        reply_oid=roid, t=time.time())
            self.history.extend([dict(role="user", text=text, t=0), rec2])
            self._trim_history()
            return rec2
        # 2 快路径：事实问句点查记忆，微秒级（锁内）。
        # parsed 来自问句路由器（属主消解 + 自学问法线索），不再靠手工小抄
        deferred = False
        fast = None
        learn_hint = None
        with dh.store.lock:
            parsed = None if has_visual else dh.qrouter.route(text)
            if parsed is not None and looks_like_question(text):
                # record=False：问句的原话上面 _ensure_heard 已经留下底了，
                # 再让 ask 写一遍就会在同一秒落两条一样的 obs
                ans, phr, diag = dh.ask(text, record=False)
                if not ans.abstain:
                    srcs = [s for s in (ans.sources or []) if s not in ("用户", "我")]
                    fast = dict(reply=phr, flags=diag["conflict_flags"],
                                sources=srcs, stale=bool(ans.stale),
                                degraded=bool(ans.degraded), used_memory=True,
                                cited=list(ans.fact_ids))
        if fast is None and not has_visual and self.llm.configured() and parsed is None \
                and looks_like_question(text) \
                and ("我" in text or dh.ex.find_entities(text)):
            # 2.5 L2 问句解析兜底：L0/L1 没路由出来且句里有可查主体 → 问一次
            # 老师。解析合法即回填线索（自学习，落库在下面的锁内段），点查
            # 命中就直接答——省掉整趟 RAG。开放问句不问（解析必然失败）。
            # max_tokens 给足：推理模型的思维链吃 token，2000 会让预算花光在
            # reasoning 上、JSON 没生成（llm_client.py 的实测教训）
            parsed2, ans2 = llm_route_question(
                dh, lambda s, u: self.llm.chat(s, u, max_tokens=6000), text)
            if parsed2 is not None:
                learn_hint = parsed2["predicate"]
                if not ans2.abstain:
                    fast = dict(
                        reply=ans2.phrase(
                            directness=mind_policy.current_disposition(dh).directness),
                        flags=[], stale=bool(ans2.stale), used_memory=True,
                        sources=[s for s in (ans2.sources or [])
                                 if s not in ("用户", "我")],
                        cited=list(ans2.fact_ids))
        # 纯语音条 or 语音+文字：模型发语音时用 text_visible 自己选（默认纯
        # 语音，微信式）；非语音回合文字照常显示
        voice_text_visible = True
        if fast is not None:
            reply, flags, srcs = fast["reply"], fast["flags"], fast["sources"]
            used_memory, stale = True, fast["stale"]
            self.last_cited = fast["cited"]   # 记下引用了哪条 -> 下一句可动态修正
            voice_payload = None
        elif self.llm.configured():
            # 3a 敷衍闸门（dh/brain/policy 的 defer 分支，网页端首次生效）：
            # 此刻说不动 + 这句话本身没内容（解析不出结构、认不出实体、短）
            # → 不花 3-10 秒调 LLM 硬凑，按人的样子应一声。CLI 侧早已有，
            # 这里补齐「情绪改控制流」在网页端的最后一处缺位。
            if not has_visual and mind_policy.should_defer(dh, text, parsed, True):
                reply = mind_policy.defer_line(dh)
                # used_memory=False：敷衍一声没引用记忆，别让前端挂「用了记忆」徽章
                flags, srcs, used_memory, stale = [], [], False, False
                voice_payload, deferred = None, True
                self.last_cited = []
            else:
                deferred = False
                # 3 慢路径：langgraph 工具循环——send_voice 等工具由模型自己
                # 决定调用与否（想听你说话/发条语音/它自己判断应景），音频零落盘。
                # 记忆上下文锁内取好，LLM 在锁外飞——插话随时进来
                resume = self._resume_context(text)
                apr = None
                if not val_sourced:
                    apr = self._assess_event(text, vision_desc)
                # 只测本次冲击，排除等待模型时的自然衰减、插话和后续答话。
                with dh.store.lock:
                    before = dh.affect.state
                    delta = apply_appraisal(dh, apr, text, already_sourced=val_sourced)
                    after = dh.affect.state
                    if delta is not None:
                        reaction = dict(p=round(after.p - before.p, 2),
                                        a=round(after.a - before.a, 2))
                    # reaction 只记录当下事件的冲击，回忆引发的情绪单独叠加。
                    ctx = collect_context(dh, text)
                    feedback = (ctx.get("v2_recall") or {}).get("mood_feedback")
                    if feedback:
                        dh.apply_v2_mood_feedback(feedback)
                    if delta is not None or dh.affect.state != after:
                        dh.save_affect()
                        dh.store.commit()
                    prompt = build_system_prompt(dh, text, ctx=ctx)
                prompt += self._divergence_note()
                if resume:
                    prompt += resume
                if vision_desc:
                    prompt += ("\n【用户发来一张图片，这是你亲眼看到的画面】"
                               + vision_desc)
                elif vision_err:
                    prompt += "\n【用户发来一张图片，但你此刻没能看到】" + vision_err
                wn = self._wander_note()
                if wn:
                    prompt += "\n" + wn
                prompt += "\n" + self.VOICE_TOOL_NOTE
                # 用户明确要看文字时收走语音工具——模型在工具面前经常
                # 忽略「用户刚说要文字」的上下文，闸门比提示词可靠
                from vision.local import capability
                if (not image and "摄像头" in text and capability(text)):
                    # 明确的摄像头短问句直接取证，防止模型丢掉问题或只输出工具标记。
                    raw = self._look_camera(text).split("\n【看过画面后的最新状态】", 1)[0]
                    pending = []
                elif self.TEXT_REQ_RE.search(text):
                    prompt += ("\n【本轮禁用语音】用户明确表示想看文字，"
                               "这一轮不要调用 send_voice，直接用文字回复。")
                    messages = [{"role": "system", "content": prompt},
                                {"role": "user", "content": text}]
                    try:
                        raw = (self.llm.chat(messages[0]["content"],
                                             messages[-1]["content"],
                                             max_tokens=2000) or "").strip()
                    except Exception:                  # noqa: BLE001
                        raw = ""
                    pending = []
                else:
                    self._inflight_epoch, self._inflight_question = my_epoch, text
                    try:
                        messages = [{"role": "system", "content": prompt},
                                    {"role": "user", "content": text}]
                        raw, pending = self._run_voice_agent(messages)
                    finally:
                        self._inflight_epoch = self._inflight_question = None
                if re.search(r"<tool_call\b", raw or "", re.I):
                    # 不执行正文中的伪工具调用，也不把它写回聊天记录。
                    raw = "刚才没能拿到可靠的工具结果，请再试一次。"
                reply, _ = parse_appraisal(raw)  # 旧格式只剥标签，不重复计入
                # 语音合成不挡回话（2026-11-15 用户报「生成语音太慢」的解法）：
                # 文字先回，合成挪后台线程——好了写回听缓存 + 经历层 told，
                # 前端的对账回填机制会自动把语音条补画出来（凭 voice_id 从
                # Redis 复活）。语气的准头不受影响：合成用的 PAD 在这一刻已落定。
                voice_payload = None
                if pending:
                    threading.Thread(target=self._bg_voice, args=(pending,),
                                     daemon=True).start()
                # 模型的选择：纯语音条（默认）还是语音+一行文字。
                # ⚠ 纯语音分支的前提是「文字里没有额外内容」——正文为空
                # （模型调完工具不写字）时成立；但正文有话（自我介绍、
                # 补充说明）时，voice_text_visible=False 会把这段话整个
                # 藏掉：文字 told 不落（1599）、rec2.text 前端不上屏——
                # 用户看到的就是「正在说给你听…」泡在等一条可能要 6-7s
                # 的后台合成（2026-11-23 实测「发条语音：早上好」模型
                # 排队语音 + 正文写了「语音条发出去啦」两样都想要）。
                # 裁决：正文非空时文字必须可见——模型想两条都发，就让
                # 两条都上屏（语音条由后台合成补上，不抢正文的位置）。
                voice_text_visible = (
                    any(p.get("text_visible") for p in pending)
                    or bool((reply or "").strip()))
                flags, srcs, used_memory, stale = [], [], True, False
                self.last_cited = []
        else:
            voice_payload = None
            with dh.store.lock:
                # record=False：原话已由上面的 _ensure_heard 留底
                reply, meta = offline_reply(dh, text, record=False)
            flags, srcs, used_memory, stale = [], [], meta["used_memory"], False
            self.last_cited = []              # LLM 路径没有确切引用锚
        late = self._chat_epoch != my_epoch    # 答话期间用户又说了新话
        # 4 自己说的话也记 + 识海点亮 + 落盘（锁内）
        voice_oid = None                    # 语音条 told 的 obs_id（无语音则 None）
        with dh.store.lock:
            now = time.time()
            hear_out_reply = None
            # 纯语音条回合：文字不上屏也不单独落 told——语音 told 的摘要
            # （content[:60]）就是这条经历的记忆本体（评审口径：发语音就
            # 语音，别在前面再挂一句字）。取舍：模型若在文字里写了语音
            # 之外的额外内容，会随纯语音形态一起不进记忆——提示词已引导
            # 它把要说的话全放进语音 content。
            if reply and voice_text_visible:
                hear_out_reply = self._ensure_heard(
                    dh.hear(reply, speaker="小星", t=now + 0.01),
                    reply, "小星", now + 0.01)
            try:
                touched = [fid for out in (hear_out, hear_out_reply) if out
                           for fid in out.get("written", [])]
                if touched:
                    acc = dh.graph.diffuse({f: 1.0 for f in touched})
                    self.push_activation("对话", acc)
            except Exception:                          # noqa: BLE001
                pass
            if voice_payload:
                # 「发了语音条」作为经历入记忆（只记摘要，音频零留存；
                # id 标记供刷新后的死气泡从内存缓存复活）
                voice_oid = dh.store.add_obs(now, "told", "voice",
                                 "语音条 %.0f″[%s]：%s" % (voice_payload["seconds"],
                                                          voice_payload.get("id", ""),
                                                          (reply or text)[:60]),
                                 source="小星", rel=1, seg_bnd=0.0)
            if late:
                # 迟到的话也是补答：把打断锚标记成已了结（游移不再提它）
                dh.store.add_obs(now, "infer", "meta",
                                 "已补答：" + text[:30], source="小星",
                                 rel=3, seg_bnd=0.0)
            if learn_hint:
                # L2 学到的问法线索落库（与本轮写入同一 commit；学不成不挡回话）
                try:
                    dh.qrouter.learn(learn_hint, text, t=now)
                except Exception:              # noqa: BLE001
                    pass
            route_label = " / ".join(routes)
            route_oid = ((hear_out_reply or {}).get("obs_ids") or [voice_oid])[0]
            if route_label and route_oid:
                dh.store.set_meta("camera_route:" + str(route_oid), route_label)
            snap = mood_snapshot(dh)
            dh.save_affect()           # 情绪状态+墙钟锚持久化（隔夜衰减靠它）
            dh.store.commit()          # 消息即落盘（commit 后 PASSIVE checkpoint）
        offline = not self.llm.configured()
        # oids 给前端对账：活页面和刷新后的页面都把画过的 told 记在账上，
        # 轮询发现 state.last_told 超前就回填缺口——刷新杀掉在途请求后，
        # 回复生成完也能自动补上（2026-11-15「切识海丢回复」的防复发）
        rec2 = dict(role="xiaoxing", text=reply, mood=snap, flags=flags,
                    reaction=reaction, camera_route=route_label,
                    sources=srcs, used_memory=used_memory, offline=offline,
                    stale=stale, cited=list(self.last_cited), late=late,
                    user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                    reply_oid=((hear_out_reply or {}).get("obs_ids") or [None])[0],
                    voice_oid=voice_oid,
                    text_visible=voice_text_visible,
                    deferred=deferred, voice=self._voice_stub(voice_payload), t=time.time())
        self.history.extend([dict(role="user", text=text, t=0), rec2])
        self._trim_history()
        # LLM 补记：正则没抽出事实、但句子可能有信息 -> 后台抽取（不阻塞回复）
        # 判据与 web 之外一致：正则抽错时 written 也非空（`张姨说老王出院了`
        # 抽出 `张姨|病情|出院` 主语错人），所以看 trust 而不是 written 非空。
        if hear_out.get("trust") != "trusted" and (
                self.extractor is not None or self.llm.configured()):
            threading.Thread(target=self._late_extract,
                             args=(text, t, "用户", hear_out), daemon=True).start()
        return rec2

    def _resume_context(self, text):
        """时光回溯：用户说「继续/接着/刚才/回到」时，把最近一次被打断的
        话题从经历层取回来塞进提示词，并写下「已续上」的标记。"""
        if not any(w in text for w in ("继续", "接着", "刚才", "回到")):
            return ""
        with self.dh.store.lock:
            row = self.dh.store.con.execute(
                "SELECT payload FROM obs WHERE kind='infer' AND channel='meta' "
                "ORDER BY obs_id DESC LIMIT 1").fetchone()
            if row is None or "插了话" not in row["payload"]:
                return ""
            self.dh.store.add_obs(time.time(), "infer", "meta",
                                  "已续上：" + row["payload"][:40],
                                  source="小星", rel=3, seg_bnd=0.0)
        return "\n【之前被打断的话题】%s\n（用户说「%s」——自然地把这个话题接回去）" % (
            row["payload"], text[:20])

    def _see_image(self, image):
        """看用户发来的图：存缩略图（项目内 data/images/）+ 视觉模型描述 +
        rel=0 亲眼经历入记忆（他真的「记得」看过什么图）。
        返回 (文件名, 描述|None, 错误|None)。看不了就明说，不编造。"""
        import base64 as _b64
        from vision.look import describe_image
        try:
            head, _, b64 = image.partition(",")
            fmt = "jpg" if ("jpeg" in head or "jpg" in head) else "png"
            raw = _b64.b64decode(b64)
        except Exception as exc:               # noqa: BLE001
            return None, None, "图片解析失败：%s" % str(exc)[:80]
        name = "img_%d.%s" % (int(time.time() * 1000), fmt)
        img_dir = os.path.join(ROOT, "data", "images")
        os.makedirs(img_dir, exist_ok=True)
        with open(os.path.join(img_dir, name), "wb") as f:
            f.write(raw)
        try:
            desc = describe_image(image)
        except Exception as exc:               # noqa: BLE001
            desc, err = None, "我看不了图（%s）" % str(exc)[:100]
        else:
            err = None
        with self.dh.store.lock:
            ents = ",".join(dict.fromkeys(
                e[2] for e in self.dh.ex.find_entities(desc or ""))) or None
            self.dh.store.add_obs(time.time(), "perceive", "image",
                                  "[图片:%s] %s" % (name, desc or err or ""),
                                  source="用户", rel=0, seg_bnd=0.0,
                                  entity=ents)
        return name, desc, err

    # ------------------------------------------------ 摄像头（take_a_look）
    # 「看」是模型手里的工具：工具循环里挂出请求 -> 页面前端长轮询取走 ->
    # getUserMedia 抓一帧回传 -> 视觉模型描述 -> 描述作为工具结果回到模型。
    # 帧只在内存里过一道、不落盘——摄像头不同于聊天发图，用户没有主动
    # 选择让这张图留在磁盘上；经历层只存描述（perceive/rel=0，亲眼）。
    CAM_LOOK_TIMEOUT_S = 8.0     # 前端没开/没授权：模型得到诚实的「看不到」
    CAM_POLL_WAIT_S = 10.0       # 前端长轮询挂起时长（取请求用）
    CAM_FRAME_MAX_BYTES = 4 * 1024 * 1024

    def _look_camera(self, question, timeout=None):
        """看一眼：挂请求 -> 等前端抓帧 -> 本地确认或视觉模型描述 -> 亲眼经历入库。

        任何一环失败都返回诚实的「看不到」文案（绝不编造），不抛异常——
        工具循环里抛错会打断整轮对话。"""
        from vision.local import inspect_scene
        routes = _camera_routes.get()
        if routes is None:
            routes = []
        evt = threading.Event()
        req = {"id": uuid.uuid4().hex[:12],
               "question": (question or "").strip()[:200],
               "frame": None, "err": None, "evt": evt}
        req["pair"] = True
        with self._camera_lock:
            self._camera_req = req
        got = evt.wait(self.CAM_LOOK_TIMEOUT_S if timeout is None else timeout)
        with self._camera_lock:
            if self._camera_req is req:
                self._camera_req = None      # 过期请求下架，长轮询不再拿到
        if not got or not req["frame"]:
            routes.append("摄像头未取得画面")
            return req["err"] or "（这会儿看不到——页面没开着，或没给摄像头授权）"
        try:
            from vision.look import DEFAULT_QUESTION, describe_image
            q = "这是你的摄像头此刻拍到的画面。" + (req["question"] or DEFAULT_QUESTION)
            lum = req.get("lum")
            if isinstance(lum, (int, float)) and lum < 16:
                # 前端亮度检测：全黑多半是授权没给成功/镜头被挡——给模型准确线索，
                # 别让它对着黑帧猜「摄像头没开」
                q += ("（前端测得画面平均亮度只有 %.0f/255，近乎全黑——如果不是真的"
                      "关着灯，最可能是摄像头授权没成功或镜头被挡住）" % lum)
            original = _camera_original.get()
            local, reason, observations = inspect_scene(
                original or req["question"], req.get("previous"), req["frame"])
            facts = list(observations.values())
            note = ""
            if local:
                routes.append("本地识别")
            elif facts:
                from vision.grounding import select_evidence
                try:
                    local = select_evidence(self.llm, req["question"], facts, original)
                except Exception:
                    # 超时、格式错误都不等于需要发图。只向用户说明已确认的部分。
                    routes.append("本地 → 文字判断失败（未传图）")
                    note = "文字判断暂时不可用，我只能确认："
                    local = "".join(facts)
                if local and not note:
                    routes.append("本地 → 文字模型（未传图）")
                elif not local:
                    routes.append("本地 → 文字模型 → 视觉大模型（缺少细节）")
                    q = ("根据摄像头画面回答用户的问题：" +
                         (original or req["question"] or DEFAULT_QUESTION) +
                         "。本地初步检出" + "".join(facts) + "请以画面为准，简短回答。")
            else:
                # 没有稳定事实，文字模型没有可用的证据。
                routes.append(f"本地 → 视觉大模型（{reason if reason != '需要进一步理解' else '无稳定结果'}）")
            desc = local or describe_image(req["frame"], question=q, timeout=60)
        except Exception as exc:               # noqa: BLE001
            if routes:
                routes[-1] += " · 失败"
            return "（画面拿到了，但看不了：%s）" % str(exc)[:100]
        with self.dh.store.lock:
            ents = ",".join(dict.fromkeys(
                e[2] for e in self.dh.ex.find_entities(desc))) or None
            self.dh.store.add_obs(time.time(), "perceive", "image",
                                  "[摄像头] %s" % desc, source="自己",
                                  rel=0, seg_bnd=0.0, entity=ents)
            from vision.affect import observe
            apr = observe(self.dh, observations, time.time(), evaluate=bool(local))
            if local:
                before = self.dh.affect.state.a
                if apr is not None and apply_appraisal(self.dh, apr, "", visual=True) is not None:
                    self.dh.save_affect()
                    change = self.dh.affect.state.a - before
                    routes[-1] += f" · 视觉唤醒 {change:+.3f}"
                else:
                    routes[-1] += " · 已习惯"
            self.dh.store.commit()
        if local:
            return DirectReply(note + desc)
        # 工具调用发生在首轮评价之后，只评估新画面，不重放用户原话。
        if desc and self.llm.configured():
            apr = self._assess_event("", desc)
            with self.dh.store.lock:
                if apply_appraisal(self.dh, apr, "") is not None:
                    self.dh.save_affect()
                    self.dh.store.commit()
                    return desc + "\n【看过画面后的最新状态】" + tone_block(self.dh)
        return desc

    def camera_poll(self, wait_s=None):
        """前端长轮询：挂起到有「看」请求或超时。一次只挂一个 poller（页面一个）。"""
        wait = self.CAM_POLL_WAIT_S if wait_s is None else max(0.0, min(10.0, float(wait_s)))
        deadline = time.time() + wait
        while True:
            with self._camera_lock:
                req = self._camera_req
                if req is not None:
                    return {"pending": True, "id": req["id"],
                            "question": req["question"], "pair": req["pair"]}
            if time.time() >= deadline or self._stop.is_set():
                return {"pending": False}
            time.sleep(0.05)

    def camera_frame(self, req_id, data_uri=None, err=None, lum=None, previous=None):
        """前端回传一帧（或一个失败原因）。id 对不上 = 过期请求，拒收。"""
        with self._camera_lock:
            req = self._camera_req
            if req is None or req.get("id") != str(req_id or ""):
                return {"ok": False, "error": "no-pending-request"}
            if err:
                req["err"] = "（看不到：%s）" % str(err)[:80]
            else:
                m = re.fullmatch(r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)",
                                 data_uri or "")
                raw = None
                if not m:
                    req["err"] = "（前端回传的帧不是认识的 JPEG）"
                else:
                    try:
                        raw = base64.b64decode(m.group(1))
                    except (ValueError, TypeError):
                        req["err"] = "（前端回传的帧解不开）"
                if raw is not None and not raw.startswith(b"\xff\xd8\xff"):
                    req["err"] = "（帧不是真 JPEG）"
                elif raw is not None and len(raw) > self.CAM_FRAME_MAX_BYTES:
                    req["err"] = "（帧太大）"
                elif raw is not None:
                    req["frame"] = data_uri
                    if (req["pair"] and isinstance(previous, str)
                            and len(previous) <= 1024 * 1024
                            and previous.startswith("data:image/jpeg;base64,/9j/")):
                        req["previous"] = previous
                    try:
                        req["lum"] = max(0.0, min(255.0, float(lum)))
                    except (TypeError, ValueError):
                        req["lum"] = None
            req["evt"].set()
        return {"ok": True}

    def _ensure_heard(self, hear_out, text, speaker, t, valence=None):
        """含问词（呢/？/吗…）的句子 tick 会跳过 writer（「问句不断言」——
        那是针对事实表的），但经历层的原话永远要留底：聊天记录重建、
        时光回溯、补记锚都靠它。hear 之后没 obs 就显式补一条。

        valence（审查三轮 F1）：hear 已算出的效价随留底行落库——带情绪的
        问句是它成长证据的唯一一笔。"""
        if not (hear_out.get("obs_ids") or []):
            with self.dh.store.lock:
                oid = self.dh.store.add_obs(t, "told", "text", text,
                                            source=speaker, rel=1, seg_bnd=0.0,
                                            valence=valence)
            hear_out["obs_ids"] = [oid]
        return hear_out

    # ------------------------------------------------ 三观信条（第四本账）
    def _creed_teach_quiet(self, text, hear_out):
        """信条教学检测 + 收账（无回执）。事实层已收走（written 非空）让位；
        growth/creed 不可用（裸测试环境）静默 None。
        锁纪律（评审②硬伤）：creed 写库必须持锁——空闲巩固线程会并发碰库；
        RLock 可重入，从 1.35 锁内嵌套调用不受影响。"""
        book = getattr(getattr(self.dh, "growth", None), "creed", None)
        if book is None:
            return None
        try:
            with self.dh.store.lock:
                return book.teach(text, time.time(),
                                  already_fact=bool((hear_out or {}).get("written")))
        except Exception:                        # 信条收不进不拖垮聊天
            return None

    def _creed_retract_reply(self, text, t, hear_out=None):
        """信条收回：意图识别 → 匹配 → 扣强度 → 诚实回执。

        五条诚实纪律（两轮评审定稿）：无匹配仅在**裸收回句**时列单问询
        （长句让位给正常聊天/事实改口——评审②：泛收回句不能劫话头），
        且零变更；多命中=不猜、列候选（含模糊档）；已死信条跳过（不给
        「已收回」的假回执）；否定式（我不想收回）不触发；本来就没有
        信条时不接话。返回 rec2 或 None（非收回句）。
        rec2 带 user_oid/reply_oid（审查代理硬伤 1）：收回回执也是对话
        的一行，不记账就会被对账回填重画一遍。"""
        book = getattr(getattr(self.dh, "growth", None), "creed", None)
        if book is None or not creed_mod.has_retract_intent(text):
            return None
        try:
            with self.dh.store.lock:             # 收账持锁（同 teach）
                res = book.retract(text, t)
        except Exception:                        # 账本读不动就别抢话头
            return None
        if res.get("ambiguous"):
            reply = ("这几条都对得上你的话，收哪条你说一声：「%s」——我不猜。"
                     % "」「".join(res["ambiguous"]))
        elif res.get("matched") is not None:
            m, tier = res["matched"], res["tier"]
            if res["new"] <= 0:
                reply = ("好，「%s」这条我不再当信条了——你收回，我就放下。"
                         % m["text"])
            elif tier == "fuzzy":
                reply = ("好，「%s」这条我重新掂量过了：信的程度从 %.2f 降到 "
                         "%.2f——我说的是这条对吧？认错了你纠正我。"
                         % (m["text"], res["old"], res["new"]))
            else:
                reply = ("好，「%s」这条我重新掂量过了：信的程度从 %.2f 降到 %.2f。"
                         % (m["text"], res["old"], res["new"]))
        elif res.get("alive") and len((text or "").strip()) <= 12:
            reply = ("你教过我这几条：%s——你说的是哪一条？我没敢动。"
                     % "」「".join(r["text"] for r in res["alive"][:5]))
        else:
            return None                          # 零匹配的长句：让位正常聊天
        with self.dh.store.lock:
            roid = self._ensure_heard(self.dh.hear(reply, speaker="小星",
                                                   t=time.time() + 0.01),
                                      reply, "小星",
                                      time.time() + 0.01)["obs_ids"][0]
            snap = mood_snapshot(self.dh)
            self.dh.store.commit()
        return dict(role="xiaoxing", text=reply, mood=snap, flags=[],
                    sources=[], used_memory=False,
                    offline=not self.llm.configured(), stale=False, cited=[],
                    late=False,
                    user_oid=((hear_out or {}).get("obs_ids") or [None])[0],
                    reply_oid=roid, t=time.time())

    def history_data(self, after=None):
        """聊天记录：直接从经历层 obs 重建（用户/小星的 told 发言、语音条、
        用户发的图片）。服务器重启也不丢——obs 本来就落盘。
        「清空聊天窗口」只裁这里的视图（meta 分界时间），记忆/识海不动。
        after=obs_id 时只回该 id 之后的行——前端对账回填用（每行带 oid，
        活页面和刷新后的页面共用同一套去重账）。"""
        with self.dh.store.lock:
            cleared = self.dh.store.get_meta("chat_window_cleared_at")
            cleared = float(cleared) if cleared else None
            sql = ("SELECT obs_id, source, payload, t, channel, "
                   "(SELECT value FROM meta WHERE key='camera_route:' || obs_id) AS camera_route FROM obs "
                   "WHERE kind IN ('told','perceive') AND channel IN ('text','voice','image') "
                   "AND source IN ('用户','小星')")
            params = []
            after_id = None
            if after:
                try:
                    after_id = int(after)    # 非数字（?after=1;DROP 等）当没传——
                except (TypeError, ValueError):   # 语义无害，不炸连接（审查风险 5）
                    after_id = None
            if after_id is not None:
                sql += " AND obs_id > ?"
                params.append(after_id)
            rows = self.dh.store.con.execute(
                sql + " ORDER BY obs_id", params).fetchall()
        out = []
        for r in rows:
            if cleared is not None and r["t"] <= cleared:
                continue
            item = dict(role="user" if r["source"] == "用户" else "xiaoxing",
                        text=r["payload"], t=r["t"], channel=r["channel"],
                        oid=r["obs_id"], camera_route=r["camera_route"])
            if r["channel"] == "image":
                m = re.match(r"\[图片:([^\]]+)\]\s*(.*)", r["payload"], re.S)
                if m:
                    item["image"] = m.group(1)
                    item["text"] = m.group(2)
            elif r["channel"] == "voice":
                # 经历层只存摘要（音频零落盘）：语音条 3″[id]：内容；
                # id 是内存回听缓存的钥匙，刷新后的死气泡凭它复活
                m = re.match(r"语音条\s*(\d+)\s*″(?:\[([0-9a-f]+)\])?[：:]\s*(.*)",
                             r["payload"], re.S)
                if m:
                    item["seconds"] = int(m.group(1))
                    item["voice_id"] = m.group(2)
                    item["text"] = m.group(3)
            out.append(item)
        return dict(history=out)

    def _purge_voice_cache(self):
        """清空对话时同步清语音回听缓存——缓存只为聊天窗口的展示服务
        （用户裁决：两者动态相关），窗口都没了缓存就没存在的意义。
        记忆不受影响：经历层的语音摘要照常保留。"""
        self._voice_mem.clear()
        try:
            if self._voice_redis is None:
                self._voice_redis_connect()
            if self._voice_redis is not None:
                n = 0
                for k in self._voice_redis.scan_iter(match="voice_cache:*",
                                                     count=100):
                    self._voice_redis.delete(k)
                    n += 1
                if n:
                    print("      [清空对话：已同步清掉 %d 条语音回听缓存]" % n)
        except Exception:                    # noqa: BLE001
            self._voice_redis = None         # 连接死了：下次惰性重连

    def clear_chat(self):
        """清空聊天窗口：经历/记忆/识海一律不动，只把窗口重建的分界时间
        写进 meta（持久，重启后依然只显示分界之后的对话）。
        语音回听缓存同步清——它只为聊天窗口的展示服务（动态相关）。"""
        with self.dh.store.lock:
            self.dh.store.set_meta("chat_window_cleared_at", repr(time.time()))
            self.dh.store.commit()
        self.history = []          # 本页消息列表同步清（回放已按分界过滤，
                                   # 但列表本身留着会随 insert 无界增长）
        self._purge_voice_cache()
        return dict(ok=True)

    def _late_extract(self, text, t, speaker, hear_out):
        """LLM 补记：五道闸门 -> 写回 -> 识海点亮「回味」。失败静默（obs 永远在）。"""
        if not self._extract_busy.acquire(blocking=False):
            return                               # 上一条还没抽完，丢给下一条
        try:
            ex = self.extractor
            if ex is None and self.llm.configured():
                from dh.extract.llm import LLMExtractor, default_registry
                ex = LLMExtractor(
                    lambda sys_p, usr: self.llm.chat(sys_p, usr, temperature=0.1),
                    registry=default_registry(), extractor=self.dh.writer.ex)
                self.extractor = ex
            if ex is None:
                return
            topics = [it["text"] for it in self.dh.wm.items[-2:]]
            cands, _ = ex.extract(text, topics)
            if not cands:
                return
            with self.dh.store.lock:
                obs_ids = hear_out.get("obs_ids") or []
                obs_id = obs_ids[0] if obs_ids else None
                if obs_id is None:               # 问句路径没有 writer hear——补一条 obs
                    obs_id = self.dh.store.add_obs(t, "told", "text", text,
                                                   source=speaker, rel=1, seg_bnd=0.0)
                def _learn(name):
                    if self.dh.writer.ex.learn_alias(name):
                        self.dh.store.alias_learn(name, name)
                out = self.dh.writer.hear_llm_candidates(
                    text, t, speaker, obs_id, cands, learn_entity_cb=_learn)
                acc = (self.dh.graph.diffuse({f: 1.0 for f in out["fact_ids"]})
                       if out["fact_ids"] else {})
            if out["fact_ids"]:
                self.dh.store.commit()       # 后台写入自己落盘
                self.push_activation("补记", acc)
                self.last_late_extract = dict(t=time.time(),
                                              fact_ids=out["fact_ids"],
                                              actions=out["actions"])
        except Exception:                        # noqa: BLE001
            pass                                 # obs 里原文永远在，丢了可重来
        finally:
            self._extract_busy.release()

    # ------------------------------------------------ 识海（记忆星图）
    def display_graph(self):
        """识海页的图：实体枢纽 + 记忆星 + 三类边（share/link/sim）。

        这是真值层的忠实投影：share 边权沿用 D/n 摊薄，sim 边按余弦
        取每星前 4 条（防头发团）。结果按 fact 数缓存，库不变不重算。
        """
        dh = self.dh
        with dh.store.lock:
            # 缓存键：各状态行数（fact 总量 + 撤回/挂起/作废分布）+ mention
            # （link 边原料）+ 带实体的 obs（co 边原料）。用状态签名而不是
            # fact 总数——挑战的三种收尾全是状态迁移、行数不变，只看总数会
            # 让星图停在旧图上（2026-11-16 实测：确认挑战后头栏 +1、星图不动）
            sig = dh.store.fact_state_signature()
            n_mention = dh.store.con.execute(
                "SELECT COUNT(*) FROM mention").fetchone()[0]
            n_ent = dh.store.con.execute(
                "SELECT COUNT(*) FROM obs WHERE entity IS NOT NULL").fetchone()[0]
            cache = getattr(self, "_graph_cache", None)
            if cache is not None and cache[0] == (sig, n_mention, n_ent):
                return cache[1]
            nodes, edges = [], []
            seen_edges = set()
            # 撤回（记忆修正）的事实不进星图——「忘了」就从海里消失。
            # challenged 同样不画：还没被采信的说法不是记忆，等用户裁决后
            # 自然出星/沉底；否则头栏（三态排除）和星图（两态排除）又会
            # 对不上——正是「记忆 6 条 vs 识海 8 颗星」那个老 bug 的形状。
            grp = dh.store.con.execute(
                "SELECT entity, COUNT(*) AS n FROM fact "
                "WHERE status NOT IN "
                "('retracted','rejected','challenged') GROUP BY entity").fetchall()
            deg = {r["entity"]: r["n"] for r in grp}
            # 纯关系实体（只作为关系的 value 出现、自己名下暂无事实）——
            # 老王的父亲这种「关系提到的亲人」也是星图上的一等枢纽
            for r in dh.store.con.execute(
                    "SELECT DISTINCT value FROM fact "
                    "WHERE predicate LIKE '关系.%'").fetchall():
                if r["value"] and r["value"] not in deg:
                    deg[r["value"]] = 0
            for r in grp:
                nodes.append(dict(id="e:" + r["entity"], kind="entity",
                                  label=r["entity"], degree=r["n"], valence=None))
            for name, n in deg.items():
                if n == 0:      # rel-only 枢纽补节点
                    nodes.append(dict(id="e:" + name, kind="entity",
                                      label=name, degree=0, valence=None))
            rows = dh.store.con.execute(
                "SELECT fact_id, entity, predicate, value, src_obs, written_t "
                "FROM fact WHERE status NOT IN "
                "('retracted','rejected','challenged') ORDER BY fact_id").fetchall()
            for r in rows:
                obs = dh.store.obs_row(r["src_obs"])
                val = None
                tip = ""
                if obs is not None:
                    tip = obs["payload"] or ""
                    if obs["valence"] is not None:
                        val = float(obs["valence"])
                    elif tip:
                        from dh.extract import Extractor
                        val = Extractor.valence(tip)
                nodes.append(dict(id="f:%d" % r["fact_id"], kind="fact",
                                  entity=r["entity"],
                                  label="%s=%s" % (r["predicate"], r["value"]),
                                  tip=tip, valence=val, t=r["written_t"],
                                  degree=1))
                w = config.EDGE_W["share"] * min(1.0, config.HUB_DEG_CAP /
                                                 max(deg.get(r["entity"], 1), 1))
                edges.append(dict(a="e:" + r["entity"], b="f:%d" % r["fact_id"],
                                  kind="share", w=round(w, 4)))
                seen_edges.add(("e:" + r["entity"], "f:%d" % r["fact_id"]))
            # link：同一事件牌子下的说法互连（零共同词靠它）
            obs2fact = {r["src_obs"]: r["fact_id"] for r in rows}
            pairs = dh.store.con.execute(
                "SELECT m1.obs_id AS oa, m2.obs_id AS ob FROM mention m1 "
                "JOIN mention m2 ON m2.event_id=m1.event_id "
                "AND m2.mention_id<>m1.mention_id").fetchall()
            for r in pairs:
                a, b = obs2fact.get(r["oa"]), obs2fact.get(r["ob"])
                if a is None or b is None or a >= b:
                    continue
                key = ("f:%d" % a, "f:%d" % b)
                if key not in seen_edges:
                    edges.append(dict(a=key[0], b=key[1], kind="link",
                                      w=config.EDGE_W["link"]))
                    seen_edges.add(key)
            # rel：关系事实（关系.X=对方实体）→ 实体-实体边（识海里把星团连起来）
            known_ents = {"e:" + r["entity"] for r in grp} | {
                "e:" + n["label"] for n in nodes if n["kind"] == "entity"}
            for r in dh.store.con.execute(
                    "SELECT entity, predicate, value FROM fact "
                    "WHERE predicate LIKE '关系.%' AND status NOT IN "
                    "('retracted','rejected','challenged')").fetchall():
                hub_a, hub_b = "e:" + r["entity"], "e:" + r["value"]
                if hub_a in known_ents and hub_b in known_ents and hub_a != hub_b:
                    key = tuple(sorted([hub_a, hub_b]))
                    if key not in seen_edges:
                        edges.append(dict(a=key[0], b=key[1], kind="rel", w=0.9))
                        seen_edges.add(key)
            # co：同一条原话里出现的多个实体（零成本兜底——RAG 思路的规则版）
            for r in dh.store.con.execute(
                    "SELECT obs_id, entity FROM obs "
                    "WHERE entity IS NOT NULL AND entity LIKE '%,%'").fetchall():
                ents = [e for e in r["entity"].split(",") if e]
                for i in range(len(ents)):
                    for j in range(i + 1, len(ents)):
                        a, b = "e:" + ents[i], "e:" + ents[j]
                        if a in known_ents and b in known_ents:
                            key = tuple(sorted([a, b]))
                            if key not in seen_edges:
                                edges.append(dict(a=key[0], b=key[1], kind="co",
                                                  w=0.3))
                                seen_edges.add(key)
            # sim：向量近邻，每星只取最强 4 条
            ids, mat = dh.store.load_matrix("fact")
            if len(ids) >= 2 and mat.shape[1] > 0:
                nrm = np.linalg.norm(mat, axis=1, keepdims=True)
                nrm[nrm == 0] = 1.0
                m = mat / nrm
                # 同 graph_layer._derive_edges：Accelerate 虚假 FP 标志
                with np.errstate(all="ignore"):
                    sim = m @ m.T
                for i in range(len(ids)):
                    cand = [(sim[i, j], j) for j in range(len(ids))
                            if j != i and sim[i, j] >= config.SIM_EDGE_MIN_COS]
                    for v, j in sorted(cand, reverse=True)[:4]:
                        a, b = int(ids[i]), int(ids[j])
                        key = ("f:%d" % min(a, b), "f:%d" % max(a, b))
                        if key not in seen_edges:
                            edges.append(dict(a=key[0], b=key[1], kind="sim",
                                              w=round(config.EDGE_W["sim"] * float(v), 4)))
                            seen_edges.add(key)
            # version 给前端判断「图变了」：状态签名按**固定状态权重**压成
            # 一个整数。不能用位置加权——challenged→superseded 这种迁移下
            # 排序后的位置会互换，两个不同状态的图算出同一个数，前端就不
            # 刷新了（2026-11-16 实测：挂起态与确认态都是 3）。
            _w = {"active": 1, "superseded": 2, "retracted": 4,
                  "challenged": 8, "rejected": 16}
            ver = sum(_w.get(k, 32) * n for k, n in sig)
            out = dict(version=ver, nodes=nodes, edges=edges)
            self._graph_cache = ((sig, n_mention, n_ent), out)
            return out

    def push_activation(self, name, acc):
        """记一次真实发生的点亮（对话扩散 / 游移路径），识海播放。

        同一批激活要喂两套图，两套图认的键不同：
          "f:<fact_id>" 旧识海（fact 层，记忆的真值投影）
          "o:<obs_id>"  新识海星云（obs 全表，画的是「说过的每句话」）
        所以这里一次扩散出两个键空间：fact_id 直接做 f: 键，再经
        fact.src_obs 折回原话做 o: 键——「点亮」在星云里落到的是
        **触发这次回忆的那句话**，而不是抽象的三元组，这才看得出
        「对话流过星云」的样子。
        """
        acc = {"f:%s" % k: round(float(v), 4) for k, v in acc.items() if v > 0.005}
        if not acc:
            return
        obs = {}
        try:
            fids = [int(k[2:]) for k in acc]
            q = ("SELECT fact_id, src_obs FROM fact WHERE fact_id IN (%s) "
                 "AND src_obs IS NOT NULL" % ",".join("?" * len(fids)))
            for fid, oid in self.dh.store.con.execute(q, fids).fetchall():
                obs["o:%s" % oid] = acc.get("f:%s" % fid, 1.0)
        except Exception:                          # noqa: BLE001
            obs = {}
        self.activations.append(dict(t=time.time(), name=name, acc=acc, obs=obs))
        del self.activations[:-4]

    def state(self):
        with self.dh.store.lock:
            return self._state_locked()

    def _state_locked(self):
        dh = self.dh
        # 口径对齐（2026-11-15 用户报告「记忆 6 条 vs 识海 8 颗星」）：识海
        # 星星数的是 status NOT IN ('retracted','rejected','challenged') 的
        # fact（含被修正的旧说法——星图上是暗星），头栏这里原来只数 active，
        # 两个数对不上。现在同口径。challenged 两边都不数：它还没被采信，
        # 既不是星也不是账。
        n_active = dh.store.con.execute(
            "SELECT COUNT(*) FROM fact WHERE status NOT IN "
            "('retracted','rejected','challenged')").fetchone()[0]
        # 最近一条对话 told 的 obs_id：前端拿它和「已画出的最后一条」对账，
        # 差了就回填——页面刷新杀掉在途请求后，回复生成完也能自动补上。
        # 分界时间过滤（审查风险 6）：清屏后刷新的页面 lastToldId 从 0 起，
        # 不过滤的话旧最大 id 恒超前 → 每拍空转回填永不收敛
        cleared = dh.store.get_meta("chat_window_cleared_at")
        cleared = float(cleared) if cleared else None
        told_sql = ("SELECT COALESCE(MAX(obs_id), 0) FROM obs "
                    "WHERE kind='told' AND channel IN ('text','voice','image') "
                    "AND source IN ('用户','小星')")
        told_params = []
        if cleared is not None:
            told_sql += " AND t > ?"
            told_params.append(cleared)
        last_told = dh.store.con.execute(told_sql, told_params).fetchone()[0]
        # 空态首页（hero）数据（2026-11-29 用户裁决：仅聊天窗口空时展示）：
        # ·「今天记了 N 条」= 今天 0 点起的经历增量（与右栏「经历」同口径，
        #   都是 obs 全表，只裁时间段）——副标题「今天心情不错，记了 N 条」用
        # ·「上次话题」= 最近一条 ≥6 字的用户原话（文本/语音）——长度门槛
        #   天然跳过「？」「哈哈」这类零信息短句，不做任何语义理解；语音条
        #   目前只有小星发（source=小星），voice 在这里是未来兜底。清屏标记
        #   在场时只看被清之前的内容：hero 只在窗口空时展示，而窗口空 ⇒
        #   清屏后没有新 told ⇒ 指回的正好是被清掉的那段对话（与 last_told
        #   回填同一条时间线纪律）
        _lt = time.localtime()
        _day0 = time.mktime((_lt.tm_year, _lt.tm_mon, _lt.tm_mday,
                             0, 0, 0, 0, 0, -1))
        n_today = dh.store.con.execute(
            "SELECT COUNT(*) FROM obs WHERE t >= ?", (_day0,)).fetchone()[0]
        topic_sql = ("SELECT payload FROM obs WHERE kind='told' "
                     "AND source='用户' AND channel IN ('text','voice') "
                     "AND length(payload) >= 6")
        topic_params = []
        if cleared is not None:
            topic_sql += " AND t < ?"
            topic_params.append(cleared)
        topic_sql += " ORDER BY t DESC LIMIT 1"
        _trow = dh.store.con.execute(topic_sql, topic_params).fetchone()
        last_topic = _trow[0] if _trow else None
        return dict(mood=mood_snapshot(dh),
                    narrs=[r[1] for r in dh.store.self_narrs()],
                    wander=self.last_wander,
                    activations=list(self.activations),
                    llm=self.llm.masked(),
                    tts=self.tts_state(),
                    ui=self.ui_config(),
                    voice_ref=self.voice_ref_meta(),
                    n_facts=n_active,
                    last_told=last_told,
                    n_obs=dh.store.obs_count(),
                    n_obs_today=n_today,
                    last_topic=last_topic)

    # ------------------------------------------------ 联想记忆
    def related_for(self, text, exclude_facts=(), focus="", question=""):
        """对话内自动联想：激活扩散 → 排版好的关联记忆文本（给 recall_related
        工具用）。人聊到某个话题时，相关记忆会自己涌上来——不是按钮触发的
        功能，是联想的自然形态。
        focus：点名往哪个方向挖（人名/话题词）——救活「本轮文本解析不出
        实体」的场景；question：一句想查清的问题，走语义检索并入候选。
        深挖（RECALL_DIG_DEPTH 轮）：从上轮 top 结果里发现新实体（value/
        entity 是登记过的实体）再扩散一环——连锁联想一环扣一环长出来。
        exclude_facts 用来排除本轮刚写的事实。"""
        dh = self.dh
        with dh.store.lock:
            ents = self._recall_entities(text, focus)
            if not ents:
                return ""
            # ① 激活扩散，逐轮深挖：每轮从上轮 top 结果里发现新实体
            acc = {}
            frontier = list(ents)
            used_ents = set(ents)
            tried = set(ents)               # 查过实体的候选串不再重复解析
            for _ in range(max(1, config.RECALL_DIG_DEPTH)):
                if not frontier:
                    break
                round_acc = dh.graph.activate_for_entities(frontier)
                for fid, act in round_acc.items():
                    if act > acc.get(fid, 0.0):
                        acc[fid] = act
                frontier = []
                for fid, _act in sorted(round_acc.items(),
                                        key=lambda kv: -kv[1])[:6]:
                    row = dh.store.fact_row(int(fid))
                    if row is None:
                        continue
                    for cand in (row["entity"], row["value"]):
                        if not cand or cand in tried:
                            continue
                        tried.add(cand)     # 解析过一次的串不重查（有界）
                        found = dh.ex.find_entities(cand)
                        canon = found[0][2] if found else None
                        if canon is None and cand in dh.ex.alias:
                            canon = cand
                        if canon and canon not in used_ents:
                            used_ents.add(canon)
                            frontier.append(canon)
            # ② question 语义检索并入候选：真嵌入模型才做（hash256 向量的
            #    相似度是噪音，embed.py 给两种嵌入都挂了 model_name，必须
            #    显式排除）；语义路出语不碍扩散路——诚实降级
            if question.strip():
                _model = getattr(dh.retriever.embed_fn, "model_name", "")
                if _model and _model != "hash256":
                    try:
                        # 锚定本轮扩散分布的中位（top6 的第 4 名），语义命中
                        # 排中不排首——常数 0.5 会随种子数漂移
                        vals = sorted(acc.values(), reverse=True)
                        anchor = vals[min(3, len(vals) - 1)] if vals else 0.5
                        for kind, rid, _score in dh.retriever.recall(
                                query_text=question)[:4]:
                            if kind == "fact" and int(rid) not in acc:
                                acc[int(rid)] = anchor
                    except Exception:               # noqa: BLE001
                        pass
            if not acc:
                return ""
            lines = []
            seen_keys = set()
            exclude = set(exclude_facts or ())
            n = 0
            for fid, act in sorted(acc.items(), key=lambda kv: -kv[1]):
                row = dh.store.fact_row(int(fid))
                if row is None or row["status"] == "retracted" or int(fid) in exclude:
                    continue
                key = (row["entity"], row["predicate"])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                obs = dh.store.obs_row(row["src_obs"])
                tag = config.REL_LABEL.get(int(row["rel"] or 0), "?")
                src = ""
                if obs is not None and obs["source"] and obs["source"] not in ("用户", "我"):
                    src = "（%s说的）" % obs["source"]
                lines.append("【%s】%s的%s是%s%s" % (
                    tag, row["entity"], row["predicate"], row["value"], src))
                n += 1
                if n >= 6:
                    break
            if lines:
                self.push_activation("联想", {("f:%d" % k): 1.0 for k, _ in
                                             sorted(acc.items(), key=lambda kv: -kv[1])[:6]})
            return "\n".join(lines)

    def _recall_entities(self, text, focus):
        """联想的实体解析：本轮文本 + focus 点名，两路合并。
        focus 救活「文本解析不出实体」的场景——点名「老王」就能挖老王。"""
        dh = self.dh
        ents = []
        if text:
            parsed = dh.ex.parse(text) or dh.qrouter.route(text)
            ents = [e[2] for e in parsed["entities"]] if parsed else \
                [k for k in dh.ex.alias if k in text]
        if focus.strip():
            named = {e[2] for e in dh.ex.find_entities(focus)}
            # 子串匹配带最小长度护栏（focus 是模型可控输入，「王」这类单字
            # 会把整个姓氏圈全召来）
            named.update(k for k in dh.ex.alias
                         if len(k) >= 2 and (k in focus
                                             or any(n and len(n) >= 2
                                                    and n in focus
                                                    for n in dh.ex.alias[k])))
            for canon in named:
                if canon not in ents:
                    ents.append(canon)
        return list(dict.fromkeys(ents))

    # ------------------------------------------------ 记忆修正
    def memories(self):
        """修正面板的数据：全部未撤回的事实，带原文出处与来源分级。"""
        with self.dh.store.lock:
            rows = self.dh.store.con.execute(
                "SELECT f.fact_id, f.entity, f.predicate, f.value, f.status, "
                "f.rel, f.conf, f.valid_from, o.source, o.payload "
                "FROM fact f LEFT JOIN obs o ON o.obs_id=f.src_obs "
                "ORDER BY f.entity, f.predicate, f.fact_id").fetchall()
            out = [dict(fact_id=r["fact_id"], entity=r["entity"],
                        predicate=r["predicate"], value=r["value"],
                        status=r["status"], rel=int(r["rel"] or 2),
                        conf=r["conf"], t=r["valid_from"],
                        source=r["source"] or "",
                        obs=(r["payload"] or "")[:80])
                   for r in rows]
            return dict(memories=out)

    def correct(self, fact_id, entity=None, predicate=None, value=None):
        """修正一条记忆——写「修正后的事实」，双时态存储自己料理旧账：

        只改值：write_fact 正常取代（旧行 superseded，历史保留）；
        改主体/谓词：旧的三元组整个记错 -> 撤回（retracted），新事实另写；
        多值谓词改值：修正=换掉这一条，旧行撤回。
        """
        with self.dh.store.lock:
            old = self.dh.store.con.execute(
                "SELECT * FROM fact WHERE fact_id=?", (fact_id,)).fetchone()
            if old is None:
                return dict(error="no-such-fact")
            t = time.time()
            ent = (entity or old["entity"]).strip()
            pred = (predicate or old["predicate"]).strip()
            val = (value if value is not None else old["value"]).strip()
            if not val:
                return dict(error="empty-value")
            obs_text = "【修正记忆】%s的%s是%s（原记：%s的%s是%s）" % (
                ent, pred, val, old["entity"], old["predicate"], old["value"])
            # 2026-11 审查 C4：growth 证据 SQL 认 channel IN ('nurture',
            # 'correct')——旧写法把 'correct' 放进 kind 槽，面板修正的
            # 「被纠正+信任」从未生效过
            obs_id = self.dh.store.add_obs(t, "text", "correct", obs_text,
                                           source="用户", rel=1, seg_bnd=0.0)
            fid, _ = self.dh.store.write_fact(
                ent, pred, val, t, obs_id, rel=1, conf=0.95,
                force_new=True, revive_ok=True)
            changed_key = (ent != old["entity"] or pred != old["predicate"])
            if changed_key or (fid != fact_id and self.dh.store.is_multi(pred)):
                self.dh.store.retract_fact(fact_id)   # 修正=换掉这一条
            self.dh.store.commit()
            if changed_key or val != old["value"]:
                self.dh.retract_v2_obs(old["src_obs"], t)
            return dict(ok=True, fact_id=fid, changed_key=changed_key)

    def forget(self, fact_id):
        """撤回一条记忆（用户语义确认过：撤回不删经历，历史回放仍可还原）。"""
        with self.dh.store.lock:
            t = time.time()
            ok = self.dh.store.retract_fact(fact_id, t)
            if ok:
                self.dh.store.commit()
                old = self.dh.store.fact_row(fact_id)
                self.dh.retract_v2_obs(old["src_obs"], t)
            return dict(ok=ok, retracted=bool(ok))

    # ------------------------------------------------ 调教台（第五本账）
    def _tuner(self):
        """惰性取解析器：LLM 只在真的点「解析」时才需要。"""
        from dh.growth.tune import Tuner
        llm = None
        if getattr(self, "llm", None) is not None and self.llm.configured():
            # 解析是「把一段话翻译成结构化指令」，要温度低、输出短：
            # temperature=0 + 小 max_tokens 让它老老实实吐 JSON，不许自由发挥
            # temperature=0 锁自由发挥；max_tokens=2000——900 会被
            # deepseek 思维链吃光导致 JSON 截断（finish=length，正文空）
            llm = lambda system, user: self.llm.chat(          # noqa: E731
                system, user, temperature=0.0, max_tokens=2000)
        return Tuner(llm_chat=llm, store=self.dh.store)

    def tune_parse(self, payload):
        """第一段：解析成草案，**不落库**。

        草案住进程内存（DraftCache）而不是库：账本记事实，草案不是事实——
        落库后用户放弃 → append-only 删不掉 → 永久垃圾行；而且低置信/解析
        失败的输入一旦落库，directive_live() 的过滤就多一个分支，读到它的
        地方越多漏的概率越大。
        """
        text = (payload or {}).get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            return dict(error="bad-text")
        draft = self._tuner().parse(text)
        if draft.get("error"):
            return draft
        did, exp = self._drafts.put(draft)
        n = (len(draft["traits"]) + len(draft["faces"])
             + len(draft["styles"]) + len(draft["creeds"]))
        return dict(draft_id=did, expires_at=exp,
                    ttl_s=self._drafts.ttl,
                    source=draft["source"], degraded=draft["degraded"],
                    echo=draft["echo"], traits=draft["traits"],
                    faces=draft["faces"], styles=draft["styles"],
                    creeds=draft["creeds"], unparsed=draft["unparsed"],
                    duplicates=draft["duplicates"], n_items=n,
                    limits=dict(text_max=self.TUNE_TEXT_MAX,
                                styles_max=self.TUNE_MAX_STYLES,
                                traits_max=self.TUNE_MAX_TRAITS,
                                creeds_max=1))

    def tune_commit(self, draft_id):
        """第二段：把草案真的落地。

        一个临界区包四件事（record → tutor → creed.teach → commit）：拆开
        会让空闲线程的 shape/prevalidate 插进来，丢更新或把半个调教写进去。
        """
        payload, err = self._drafts.take(draft_id or "")
        if err:
            return dict(error=err)
        applied, skipped = [], []
        now = time.time()
        from dh.growth.persona import Persona
        with self.dh.store.lock:
            persona = Persona(self.dh)
            book = persona.directives
            # 容量闸：活着的条数 + 本次新增不能超过上限
            n_live = len(book.live_rows())
            if n_live >= self.TUNE_MAX_ACTIVE:
                return dict(error="too-many-active", limit=self.TUNE_MAX_ACTIVE,
                            n_active=n_live)
            # ---- ① 账本（面偏置 + 风格 + 信条归属）
            items = []
            for t in payload.get("traits") or []:
                items.append(dict(kind="trait", trait=t["trait"],
                                  delta=t["delta"], why=t.get("why")))
            for f in payload.get("faces") or []:
                items.append(dict(kind="face", face=f["face"],
                                  delta=f["delta"], why=f.get("why")))
            for s in payload.get("styles") or []:
                items.append(dict(kind="style", text=s["text"],
                                  rule=s.get("rule"), why=s.get("why")))
            rec = book.record(items, payload.get("echo") or "", t=now)
            applied.extend(dict(kind=a["kind"], id=a["id"], text=a["text"],
                                effective=("next-reply" if a["kind"] == "style"
                                           else "immediate"))
                           for a in rec)
            # ---- ② 特质层（立即生效，撞顶如实回报）
            moves = {}
            for t in payload.get("traits") or []:
                moves[t["trait"]] = moves.get(t["trait"], 0.0) + float(t["delta"])
            if moves:
                try:
                    res = persona.tutor(moves, t=now, key=payload.get("echo") or "")
                    if res.get("clamped"):
                        for c in res["clamped"]:
                            applied.append(dict(
                                kind="clamp", trait=c["trait"],
                                text="%s 想调 %+.2f，实际只动了 %+.2f（出厂 %.2f，"
                                     "一生最多到 %.2f）" % (
                                         c["trait"], c["want"], c["got"],
                                         persona.traits.seed()[c["trait"]], c["hi"]),
                                effective="clamped"))
                except Exception as e:           # noqa: BLE001
                    skipped.append(dict(kind="trait", text=str(e)[:80]))
            # ---- ③ 信条层（走既有六道守卫，不重复解析）
            for c in payload.get("creeds") or []:
                try:
                    hit = persona.creed.teach(c["text"], now)
                    if hit:
                        applied.append(dict(kind="creed", text=hit["text"],
                                            effective="immediate",
                                            strength=hit["strength"]))
                    else:
                        skipped.append(dict(kind="creed", text=c["text"],
                                            why="guard"))
                except Exception as e:           # noqa: BLE001
                    skipped.append(dict(kind="creed", text=str(e)[:80]))
            # ---- ④ 留痕（obs：这条调教什么时候发生的）
            try:
                self.dh.store.add_obs(
                    now, "infer", "tune",
                    "【调教】%s" % (payload.get("echo") or "")[:60],
                    source="用户", rel=1, seg_bnd=0.0, valence=0.0,
                    salience=config.EMO_SAL_BASE)
            except Exception:                    # noqa: BLE001
                pass
            self.dh.store.commit()
        return dict(ok=True, applied=applied, skipped=skipped,
                    unparsed=payload.get("unparsed") or [],
                    n_active=len(book.live_rows()),
                    tune_bias=book.face_bias(),
                    tune_trait_sum=book.trait_sum())

    def tune_list(self):
        """调教账本列表（含已收回/到期；每行带 live 实际生效值）。"""
        from dh.growth.tune import DirectiveBook
        book = DirectiveBook(self.dh.store)
        rows = book.panel_list()
        return dict(tunes=rows, n_active=len([r for r in rows if r["live"]]),
                    limits=dict(active_max=self.TUNE_MAX_ACTIVE,
                                text_max=self.TUNE_TEXT_MAX))

    # ------------------------------------------------ 人设卡（第六本账）
    def card_set(self, payload):
        """贴人设卡：整段角色扮演底稿，覆盖式替换，立即生效（下一轮 LLM
        的 system prompt 就带上）。不拆数值——底稿是「怎么演」，特质账本
        是「底层性格」，拆了会让成长层历史变成谎言。"""
        text = (payload or {}).get("text") or ""
        from dh.growth.card import looks_like_card
        res = self.dh.growth.card.set(text)
        if res.get("error"):
            return res
        # 卡的落留也要留痕（第六本账有账）：贴卡是一次重大人格事件
        with self.dh.store.lock:
            self.dh.store.add_obs(time.time(), "infer", "tune",
                                  "【人设卡】贴了一张 %d 字的角色设定%s"
                                  % (res["n_chars"],
                                     "（替换旧卡 %d 字）" % res["prev_n"]
                                     if res["replaced"] else ""),
                                  source="用户", rel=1, seg_bnd=0.0,
                                  valence=0.0, salience=config.EMO_SAL_BASE)
            self.dh.store.commit()
        # 换代后必须重写快照文件：persona.md 里「## 自我叙事」段是落盘的
        # 旧世代结论，光改 meta 不会动文件——2026-12-01 实测贴卡后 md 里
        # 仍留着「我最近变得皮实了」。write_md 读的是当前世代的 self_narrs()，
        # 重写一次就干干净净（新世代为空则落「- （还没有）」）。
        try:
            self.dh.growth.write_md(time.time())
        except Exception:                    # noqa: BLE001  快照写不出来不挡贴卡
            pass
        res["looks_like_card"] = looks_like_card(text)
        # LLM 读卡打分：把卡里可量化的性格声明落成特质份额（scope='card'），
        # 撕卡时整批回收——面板显示与卡声明对账，成长层不撒谎。
        res["scores"] = None
        if self.llm.configured():
            try:
                from dh.growth.card_scores import (build_card_prompt,
                                                   parse_card_scores,
                                                   apply_card_traits)
                _cp = build_card_prompt(text)
                raw = self.llm.chat(_cp, "只输出 JSON",
                                    temperature=0, max_tokens=2000)
                scores = parse_card_scores(raw, text)
                if not scores:
                    # deepseek 推理模型偶发跑偏（回推理文本不回 JSON），
                    # 重试一次——两次都偏才算真偏
                    raw = self.llm.chat(_cp, "只输出 JSON 数组，不要解释",
                                        temperature=0, max_tokens=2000)
                    scores = parse_card_scores(raw, text)
                if scores:
                    applied = apply_card_traits(self.dh, scores, time.time())
                    res["scores"] = applied["applied"]
                    res["traits_note"] = applied["note"]
                    _tu = applied.get("tutor") or {}
                    res["traits_new"] = {k: round(float(v), 3)
                                         for k, v in (_tu.get("new") or {}).items()}
                    res["traits_clamped"] = _tu.get("clamped") or []
            except Exception as exc:            # noqa: BLE001
                # 打分不是贴卡的必要条件——失败只记录，卡照常生效
                res["scores_error"] = str(exc)[:120]
        res["hint"] = ("下一轮对话起生效；想恢复出厂人格就撕掉这张卡。"
                       "换卡会清空他对自己的旧结论（「我最近变敏感了」这类），"
                       "新卡下重新长。"
                       + ("性格账本已按卡调整：" + res["traits_note"]
                          if res.get("traits_note") else ""))
        return res

    def card_clear(self):
        """撕卡：恢复出厂人格 + 整批回收卡带来的特质份额。幂等。"""
        res = self.dh.growth.card.clear()
        if res.get("removed"):
            # 撕卡也换代（card.clear 内部已 bump），同样要把 persona.md 重写
            # 一次，否则文件里还留着上一张卡下的旧自我叙事。
            try:
                self.dh.growth.write_md(time.time())
            except Exception:               # noqa: BLE001
                pass
            try:
                from dh.growth.card_scores import revoke_card_traits
                res["traits_revoked"] = revoke_card_traits(self.dh, time.time())
            except Exception:                   # noqa: BLE001
                res["traits_revoked"] = 0
            with self.dh.store.lock:
                self.dh.store.add_obs(time.time(), "infer", "tune",
                                      "【人设卡】撕掉了角色设定，恢复出厂人格",
                                      source="用户", rel=1, seg_bnd=0.0,
                                      valence=0.0, salience=config.EMO_SAL_BASE)
                self.dh.store.commit()
        return res

    def card_get(self):
        return self.dh.growth.card.preview()

    def tune_revoke(self, row_id):
        """撤销一条调教。幂等（照 forget 的纪律：重复撤不抛错）。"""
        from dh.growth.tune import DirectiveBook
        try:
            rid = int(row_id or 0)
        except (TypeError, ValueError):
            return dict(error="bad-id")
        with self.dh.store.lock:
            book = DirectiveBook(self.dh.store)
            res = book.revoke(rid)
            if res.get("revoked"):
                self.dh.store.commit()
            return res

    # ------------------------------------------------ 语音（CosyVoice）
    def tts_state(self):
        """/api/state 用的语音可用性快照。untried 时不加载模型，只做轻量探测。"""
        dev = getattr(self._tts, "device", None) if self._tts_state == "ready" else None
        supported = self._tts_state == "ready"
        if self._tts_state == "untried":
            from voice import tts_model_ready
            supported = tts_model_ready()
        return dict(state=self._tts_state, supported=supported,
                    device=dev, error=self._tts_error)

    def _get_tts(self):
        with self._tts_lock:
            if self._tts_state == "ready":
                return self._tts
            if self._tts_state == "failed":
                return None
            try:
                from voice import get_tts_class
                self._tts = get_tts_class()()   # Windows/macOS 自动分派
                self._tts_state = "ready"
                meta = self.voice_ref_meta()    # 加载完成：应用用户克隆音色（若有）
                if meta["on"] and hasattr(self._tts, "use_reference"):
                    try:
                        self._tts.use_reference(
                            self.VOICE_REF_HEADER + meta["transcript"],
                            self.voice_ref_path())
                    except Exception as exc:         # noqa: BLE001
                        print("      [音色应用失败，保持默认：%s]" % str(exc)[:120])
                return self._tts
            except Exception as exc:                 # noqa: BLE001
                self._tts_error = str(exc)[:200]
                self._tts_state = "failed"
                return None

    def speak(self, text, rate=1.0, pitch=1.0, energy=1.0, tone="neutral"):
        """文字 -> 语音条：合成到内存、base64 直达前端——本地零音频文件。

        tone 是真正的语气通道（CosyVoice3 的 instruct，见 voice/tone.py）：
        rate/pitch/energy 只在它上面做 ±10% 微调。不传就是平常语气。

        纯合成，不碰记忆。经历层的那条 channel='voice' 摘要由调用方写：
        agent 的 send_voice 工具走 _run_voice_agent -> on_chat（chat_service
        第 596 行的 add_obs），降级路走 _voice_reply。语音该不该发由模型自己
        判断，前端不提供「把上一句念出来」的入口。
        首次调用会加载模型，HTTP 阻塞十几秒。"""
        tts = self._get_tts()
        if tts is None:
            return dict(error="tts-unavailable", message=self._tts_error or "")
        import io
        import base64
        import soundfile as _sf
        with self._speak_lock:
            if hasattr(tts, "render"):            # Mac/便携版：内存直达
                audio, sr = tts.render(text, rate, pitch, energy, tone)
                buf = io.BytesIO()
                _sf.write(buf, audio, sr, format="WAV")
                seconds = round(len(audio) / sr, 1)
            else:                                 # Windows 版：临时文件读完即删
                import tempfile
                fd, tmp = tempfile.mkstemp(suffix=".wav")
                os.close(fd)
                try:
                    tts.speak(text, tmp, rate=rate, pitch=pitch, energy=energy,
                              tone=tone)
                    with open(tmp, "rb") as f:
                        raw = f.read()
                    info = _sf.info(tmp)
                    seconds = round(info.duration, 1)
                finally:
                    os.remove(tmp)
                buf = io.BytesIO(raw)
        uri = "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()
        return dict(voice=dict(data=uri, seconds=seconds, tone=tone),
                    state=self._tts_state, device=getattr(tts, "device", None))

    # ------------------------------------------------ 配置
    def get_settings(self):
        return self.llm.masked()

    def set_settings(self, payload):
        """保存 API Key 等配置到本机文件（.gitignore 已排除，不进 git）。"""
        keep = {}
        if os.path.exists(self.settings_path):
            try:
                with open(self.settings_path, encoding="utf-8") as f:
                    keep = json.load(f)
            except (OSError, ValueError):
                keep = {}
        for k in ("api_key", "base_url", "model"):
            if k in payload:
                v = (payload[k] or "").strip()
                if v:
                    keep[k] = v
                else:
                    keep.pop(k, None)          # 空值 = 清除
        os.makedirs(os.path.dirname(self.settings_path), exist_ok=True)
        with open(self.settings_path, "w", encoding="utf-8") as f:
            json.dump(keep, f, ensure_ascii=False, indent=1)
        return self.get_settings()

    def test_settings(self):
        return self.llm.test()
