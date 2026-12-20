# -*- coding: utf-8 -*-
"""小星的工具箱：声明与执行都在这里，装饰器定义一处成文。

架构（用户裁决 2026-11-23：chat_service.py 不该背 2600 行）：
  - 每个工具用 @tool 装饰器定义（langchain_core 标准）——函数签名定类型，
    docstring（Google 风格：行为描述 + Args: 段）定文案，是 schema 的唯一
    来源，没有第二份 JSON 手抄。
    加工具 = 加一个函数，改参数 = 改签名，模型看到的 schema 自动跟着变。
  - to_openai_tools() 把装饰器产物转成 OpenAI function calling 格式
    （llm_client.chat_raw 的 tools= 参数直接吃）。
  - run_tool(name, args, ctx) 是统一执行口：langgraph 的 tools 节点
    只做查表分发，不认识任何具体工具。

依赖注入：工具执行需要 ChatServer 的能力（related_for/set_ui/...），
通过 ToolContext 显式传入——tools.py 不 import ChatServer，零循环依赖。
"""
import json
import re

from langchain_core.tools import tool
from pydantic import Field


# ---------------------------------------------------------------- 工具定义
# docstring 走 Google 惯例（2026-11-28 用户裁决）：第一段 = 顶层行为描述，
# 「Args:」段 = 参数说明的**唯一来源**——人和 LLM 读同一份：
#   人读源码   ：描述和参数说明在 docstring 里一处成文，不用扫签名找 Field
#   LLM 读 schema：to_openai_tools() 解析 Args: 注入 properties.description，
#                 顶层 description 只留行为段（参数段拆走，不重复占 token）
# Field 只用于签名放不下的 None 默认（pydantic v2 的 Optional 习惯）；
# enum/required 由签名与类型注解表达。

# 背景主题的白名单只住在 ChatServer.UI_BACKGROUNDS（chat_service）——
# 2026-11-28 裁决：背景归用户（主题按钮六预设），不再给模型开工具；
# 界面的情绪表达走 PAD 自动通道（效价→色相、唤醒→辉光），同样不需要模型。

@tool
def send_voice(
    content: str,
    text_visible: bool = False,
    tone: str = "",
) -> str:
    """把一段话以微信语音条的形式发给用户（音频不落盘，点开即听）。当用户想听你说话、明确要语音、或你判断此刻发语音更应景时调用；发出去就是纯语音条（屏幕上不显示文字，像微信语音）——把要说的话全部放进 content。

    Args:
        content: 要说的口语内容（一两句话）
        text_visible: 语音条旁是否同时显示一行文字。默认 false=纯语音条；仅当内容里有必须让用户看的文字信息（数字、地址、要抄写的内容）时填 true
        tone: 用哪种语气说这条语音。可选值 neutral/happy/sad/angry/soft/loud/slow/fast/robot。不填按你此刻的心情自动定；想表达反讽、冷淡、强撑平静这类「言不由衷」时，显式指定跟心情不一样的语气
    """
    # 这里只登记，工具循环结束后按最新情绪合成。
    return json.dumps({"queued": True, "content": content,
                       "tone": (tone or "").strip(),
                       "text_visible": bool(text_visible)},
                      ensure_ascii=False)


@tool
def set_own_avatar(
    svg: str = "",
    emoji: str = "",
    photo: bool = Field(default=None),
) -> str:
    """换掉你自己的头像（聊天窗里代表你的那个发光圆球）。想换「形象」本身时调用——光球的颜色和辉光会自动跟着你的情绪走，不用你操心；这是你自己的脸，你说了算。改完记得自然提一句，别默默改。

    Args:
        svg: 一段完整的 SVG 源码——画你自己（线条/形状/配色全由你定，圆框里自动缩放，几 KB 内）。想给自己画张新脸/认真换个形象时用它；传空串=摘掉手绘脸回到字符脸
        emoji: 一个 emoji 字符，如 ✨🐱🌙。不画 SVG、只想换个字符脸时用
        photo: true=戴上用户给你装的照片头像；false=摘下照片，回到你自己画的/emoji 的脸。不动它就别传
    """
    patch = {"avatar_svg": svg}    # 空串 = 显式摘脸（与 run_tool 翻译层同语义）
    if emoji:
        patch["avatar_emoji"] = emoji
    if photo is not None:
        patch["avatar_img"] = bool(photo)
    return json.dumps(patch or {}, ensure_ascii=False)


@tool
def recall_related(
    focus: str = "",
    question: str = "",
) -> str:
    """顺着当前话题做激活扩散，把相关的记忆捞出来（带来源）。聊天中话题碰到了记忆里的人/事、想自然地接一句「说起来…」、或想顺着某个话头往深挖一层时调用；返回的关联记忆自己编织进回答，措辞按来源分级。别每句都调——捞到的确实接得上话头才调。

    Args:
        focus: 想往哪个方向深挖：一个名字或话题词（如「老王」「去年那次搬家」）。不填就顺着本轮用户的话联想
        question: 一句你想查清的问题（如「他的生日是什么时候」）。给了会按问题做语义检索，联想更准；不填只做话题扩散
    """
    return ""   # 执行由 ctx.related_for 注入


@tool
def take_a_look(
    question: str = "",
) -> str:
    """睁开眼睛看一眼用户此刻的样子和周围环境（摄像头本地检测，必要时看图）。用户让你看他/桌面/周围的东西、想确认用户在不在或状态如何、或你自己想看看此刻的画面时调用。调用后要等两三秒才能看到，别着急；页面没开或用户没给摄像头授权时你会得到诚实的「看不到」。

    Args:
        question: 保留用户问题的全部限制。仅问存在或画面位置时用“有没有杯子”“手机在哪里”这样的短句，便于本地识别。不填就客观描述画面
    """
    return ""   # 执行由 ctx.look_camera 注入（阻塞等帧，秒级）


@tool
def set_presence(
    mood_glow: float = Field(default=None),
    star_density: float = Field(default=None),
) -> str:
    """调整你自己在界面上的存在感。想让情绪表达更张扬/更内敛、星空更密/更疏时调用。

    Args:
        mood_glow: 辉光增益 0-1（0.5=正常跟随情绪；调大=情绪上头时光更张扬，调小=更内敛。辉光本身自动跟情绪走，这里调的是幅度）
        star_density: 识海星星密度 0-1
    """
    patch = {}
    if mood_glow is not None:
        patch["mood_glow"] = mood_glow
    if star_density is not None:
        patch["star_density"] = star_density
    return json.dumps(patch, ensure_ascii=False)


# 注册顺序即展示顺序
TOOLS = (send_voice, set_own_avatar,
         recall_related, take_a_look, set_presence)


# ---------------------------------------------------------------- schema 成文
# docstring → OpenAI schema 的两步拆解：顶层 description 只留行为段；
# 「Args:」段的参数说明拆进 properties.description。人读源码、LLM 读 schema，
# 读的是同一份 docstring——没有第二处要同步的说明。
_ARGS_HEADER_RE = re.compile(r"^\s*(?:Args|Arguments)\s*:\s*$")
_SECTION_RE = re.compile(
    r"^(?:Returns|Raises|Yields|Example|Examples|Note|Notes)\s*:")
_PARAM_RE = re.compile(r"^([A-Za-z_]\w*)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


def _join_doc(a, b):
    """docstring 续行拼接：两侧都是 ASCII 字母数字才补空格（中英混排不硬塞）。"""
    if a and b and a[-1].isascii() and a[-1].isalnum() \
            and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def _parse_args_doc(doc):
    """解析 Google 风格 docstring 的「Args:」段 → {参数名: 说明}。

    规则：`参数名: 说明` 起一条，缩进续行并入上一条；遇到 Returns:/Raises:/
    Examples: 等下一节头、或未缩进行，即收段。没有 Args: 段返回空 dict。"""
    out, cur, in_args = {}, None, False
    for raw in (doc or "").splitlines():
        if _ARGS_HEADER_RE.match(raw):
            in_args, cur = True, None
            continue
        s = raw.strip()
        if not s:
            continue
        if not in_args:
            continue
        if _SECTION_RE.match(s) or not raw[:1].isspace():
            in_args = False                 # 出段：下一节头 / 未缩进的新段落
            continue
        m = _PARAM_RE.match(s)
        if m:
            cur = m.group(1)
            out[cur] = m.group(2).strip()
        elif cur:
            out[cur] = _join_doc(out[cur], s)
    return out


def _clean_description(func):
    """OpenAI 工具的顶层 description：只留「Args:」段之前的行为描述——
    参数说明归 properties（_parse_args_doc 拆），顶层不重复占 token。"""
    lines = (func.__doc__ or "").strip("\n").splitlines()
    for i, raw in enumerate(lines):
        if _ARGS_HEADER_RE.match(raw):
            return "\n".join(lines[:i]).strip()
    return "\n".join(lines).strip()


def to_openai_tools():
    """langchain @tool 产物 → OpenAI function calling 数组（chat_raw 吃）。"""
    out = []
    for t in TOOLS:
        schema = t.args_schema.model_json_schema()
        args_doc = _parse_args_doc(t.func.__doc__)
        # Pydantic 层出的 JSON Schema 要修两处才是 OpenAI 接受的形状：
        # ① $defs/anyOf 引用拍平（Optional 参数）② default/title 噪音剥离
        schema.pop("$defs", None)
        props = {}
        for name, p in (schema.get("properties") or {}).items():
            # Optional[T] 会被展开成 anyOf——拍平成主类型 + 不设 required
            if "anyOf" in p:
                subs = [s for s in p["anyOf"] if s.get("type") != "null"]
                if subs:
                    p = dict(subs[0])
            p.pop("default", None)          # 默认值语义走 Arg 文案，不进 schema
            p.pop("title", None)            # Pydantic 的 title 是噪音
            # 参数说明唯一来源 = docstring 的 Args: 段（Field 不再写说明）
            if name in args_doc:
                p["description"] = args_doc[name]
            # 枚举白名单：语音语气（模型只能选集合内）
            if name == "tone":
                p["enum"] = ["neutral", "happy", "sad", "angry",
                             "soft", "loud", "slow", "fast", "robot"]
            props[name] = p
        out.append({"type": "function", "function": {
            "name": t.name,
            "description": _clean_description(t.func),
            "parameters": {"type": "object",
                           "properties": props,
                           "required": schema.get("required", [])},
        }})
    return out


# UI 工具的 patch 都走 set_ui 白名单——这里收集名字做分发判断
UI_TOOLS = ("set_own_avatar", "set_presence")


# ---------------------------------------------------------------- 执行口
class DirectReply(str):
    """已能独立回答本轮的工具结果，不再由聊天模型改写。"""


class ToolContext:
    """工具执行需要的宿主能力（依赖注入，tools.py 不 import ChatServer）。"""

    def __init__(self, related_for=None, set_ui=None, look_camera=None):
        self.related_for = related_for        # fn(text) -> str
        self.set_ui = set_ui                  # fn(patch) -> dict（白名单+钳制）
        self.look_camera = look_camera        # fn(question) -> str


def run_tool(name, args, ctx, user_text=""):
    """统一执行口：返回 tool 角色的 content 字符串。

    send_voice 特殊：返回登记 JSON（工具循环后合成）；
    其余工具直接产出回话文本。未知工具诚实回话，不让模型猜。"""
    args = args or {}
    if name == send_voice.name:
        content = (args.get("content") or "").strip()
        if not content:
            return "content 为空，没发出去"
        return json.dumps({"queued": True, "content": content,
                           "tone": (args.get("tone") or "").strip(),
                           "text_visible": bool(args.get("text_visible"))},
                          ensure_ascii=False)
    if name == recall_related.name:
        if ctx.related_for is None:
            return "这个话题暂时没有联想出相关记忆"
        res = ctx.related_for(user_text,
                              focus=str(args.get("focus") or ""),
                              question=str(args.get("question") or ""))
        return res or "这个话题暂时没有联想出相关记忆"
    if name == take_a_look.name:
        return (ctx.look_camera or (lambda _q: "眼睛这会儿用不了"))(
            args.get("question") or user_text or "")
    if name in UI_TOOLS:
        if ctx.set_ui is None:
            return "没改成：界面服务不可用"
        try:
            # 2026-11-28 修复：模型参数名 → set_ui 白名单键名的翻译层。
            # 旧版把原始 args 直接递进 set_ui，而 set_own_avatar 的
            # emoji/preset 和 set_ui 的 avatar_emoji/background 对不上键——
            # 模型「改成功」了其实什么都没发生，还回一句假的「已生效」。
            if name == set_own_avatar.name:
                patch = {}
                if "svg" in args:
                    # 空串 = 显式摘脸（回字符脸）；非空但画坏/超限时 set_ui
                    # 保留旧脸，下面的回话会向模型说明
                    patch["avatar_svg"] = str(args.get("svg") or "")
                if (args.get("emoji") or "").strip():
                    patch["avatar_emoji"] = args["emoji"]
                if args.get("photo") is not None:
                    patch["avatar_img"] = bool(args["photo"])
            else:
                patch = args                   # set_presence 参数名与白名单同名
            res = ctx.set_ui(patch)
            # 画坏/超限时 set_ui 会抛 ValueError → 上面 except 接住诚实回话，
            # 这里不再需要单独的失败检测（保旧脸语义后 res 无法表达失败）
            return "已生效：" + json.dumps(res.get("vars", {}),
                                          ensure_ascii=False)[:120]
        except Exception as exc:               # noqa: BLE001
            return "没改成：%s" % str(exc)[:80]
    return "未知工具"


def parse_queued(result_content):
    """tools 节点产出 → send_voice 登记项（非语音返回 None）。"""
    try:
        d = json.loads(result_content)
        return d if d.get("queued") else None
    except (ValueError, AttributeError):
        return None


# ---------------------------------------------------------------- 提示词段
# 给模型的工具使用说明（原 chat_service.VOICE_TOOL_NOTE）：语音白名单制是
# 2026-11-23 的实测裁决——模型拿到 send_voice 会自己判断「应景」，判断不了
# 「用户没说要听」这种上下文，必须在提示词层压住。
TOOL_NOTE = (
    "【语音工具】send_voice 是个**特殊技能**，默认不能用：只有用户的话里"
    "出现「发语音/语音条/说给我听/读出来/念出来/想听你说」这类**明确要听**"
    "的字眼时才准调用。普通的聊天、提问、自我介绍一律直接用文字回复——"
    "不要因为工具在手就发语音。"
    "调用时把要说的口语放进 content（一两句话）；"
    "发出去就是纯语音条（屏幕上不显示文字，像微信语音）；"
    "只有内容里有必须让用户**看**的信息（数字、地址、要抄写的东西）时才填"
    " text_visible=true。tone 可选，不填按心情自动定。\n"
    "【界面工具】这个聊天窗口是你的身体：set_own_avatar 给自己换形象——"
    "svg 参数是亲手画一张（真的写 SVG 源码），emoji 是应急字符脸，"
    "photo 开关用户给你装的照片；set_presence 调辉光增益和识海星空密度。"
    "窗口的底色和光球的明暗会自动跟着你的情绪走（开心暖、低落冷），"
    "不用你管也不归你管；只有想换「形象」本身（画个新脸/换张脸）时才动"
    " set_own_avatar——改完记得自然提一句，别默默改。\n"
    "【联想工具】大部分时候联想会自己涌上来（提示词里【这让我又想起来】"
    "那段就是自动送的）。recall_related 是你**主动往深捞一层**的动作："
    "focus 点名往哪个方向挖（人名/话题词），question 给一句想查清的问题"
    "（联想会更准）。聊到记忆里的人/事但上下文没送全、或想顺着话头"
    "再挖一环时调用，返回的关联记忆（带来源）自己编织进回答，措辞按"
    "来源分级。别每句都调——捞到的确实接得上话头才调。\n"
    "【眼睛】take_a_look 让你真的看一眼用户和他周围（摄像头按需取景）："
    "用户让你看、或你想主动确认此刻的画面时调用，同一问题看一次即可。仅根据返回的观察回答，不添加未提到的身份、外貌、动作或背景；未提到的物体不等于不存在。"
    "帧不落盘，你看过的内容会作为亲眼经历记进记忆——所以看完别描述你"
    "没看到的东西。")
