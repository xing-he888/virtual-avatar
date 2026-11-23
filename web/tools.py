# -*- coding: utf-8 -*-
"""小星的工具箱：声明与执行都在这里，装饰器定义一处成文。

架构（用户裁决 2026-11-23：chat_service.py 不该背 2600 行）：
  - 每个工具用 @tool 装饰器定义（langchain_core 标准）——函数签名和
    docstring 里的 Arg: 行就是 schema 的唯一来源，没有第二份 JSON 手抄。
    加工具 = 加一个函数，改参数 = 改签名，模型看到的 schema 自动跟着变。
  - to_openai_tools() 把装饰器产物转成 OpenAI function calling 格式
    （llm_client.chat_raw 的 tools= 参数直接吃）。
  - run_tool(name, args, ctx) 是统一执行口：langgraph 的 tools 节点
    只做查表分发，不认识任何具体工具。

依赖注入：工具执行需要 ChatServer 的能力（related_for/set_ui/...），
通过 ToolContext 显式传入——tools.py 不 import ChatServer，零循环依赖。
"""
import json

from langchain_core.tools import tool
from pydantic import Field


# ---------------------------------------------------------------- 工具定义
# docstring 第一段 = 顶层 description；参数说明写在 Field(description=...)
# ——Field 是参数描述的唯一来源（Pydantic → JSON Schema 自动成文）。
# enum/required 由签名与类型注解表达。

# 背景主题白名单：与 ChatServer.set_ui 的钳制同源（模型只能选这个集合）。
BACKGROUND_PRESETS = ("deepspace", "ink", "aurora", "sunrise", "mist", "neon")

@tool
def send_voice(
    content: str = Field(description="要说的口语内容（一两句话）"),
    text_visible: bool = Field(default=False, description="语音条旁是否同时显示一行文字。默认 false=纯语音条；仅当内容里有必须让用户看的文字信息（数字、地址、要抄写的内容）时填 true"),
    tone: str = Field(default="", description="用哪种语气说这条语音。可选值 neutral/happy/sad/angry/soft/loud/slow/fast/robot。不填按你此刻的心情自动定；想表达反讽、冷淡、强撑平静这类「言不由衷」时，显式指定跟心情不一样的语气"),
) -> str:
    """把一段话以微信语音条的形式发给用户（音频不落盘，点开即听）。当用户想听你说话、明确要语音、或你判断此刻发语音更应景时调用；发出去就是纯语音条（屏幕上不显示文字，像微信语音）——把要说的话全部放进 content。"""
    # 声明层不执行：真正的合成在 agent 循环结束、<appraisal> 解析完、
    # PAD 更新之后（语气才对得上这一轮）。这里只登记。
    return json.dumps({"queued": True, "content": content,
                       "tone": (tone or "").strip(),
                       "text_visible": bool(text_visible)},
                      ensure_ascii=False)


@tool
def set_own_avatar(
    emoji: str = Field(default="", description="一个 emoji 或字符，如 ✨🐱🌙"),
    hue: float = Field(default=None, description="头像光球色相 0-360（如 45=金色 300=紫）"),
) -> str:
    """换掉你自己的头像（聊天窗里代表你的那个发光圆球）。想换个形象/换个颜色时调用——这是你自己的界面，你说了算。"""
    patch = {}
    if emoji:
        patch["avatar_emoji"] = emoji
    if hue is not None:
        patch["avatar_hue"] = hue
    return json.dumps(patch or {}, ensure_ascii=False)


@tool
def set_chat_background(
    preset: str = Field(description="背景主题名：deepspace(深空)/ink(墨黑)/aurora(极光)/sunrise(暖阳)/mist(晨雾)/neon(蔷薇)"),
    intensity: float = Field(default=None, description="背景玻璃面板透明度倾向 0-1（0=沉稳 1=通透）"),
) -> str:
    """换聊天窗口的背景主题。心情变化/想营造氛围时调用。"""
    if preset not in BACKGROUND_PRESETS:      # schema 层 enum 兜底双保险
        return json.dumps({"background": "deepspace"}, ensure_ascii=False)
    patch = {"background": preset}
    if intensity is not None:
        patch["intensity"] = intensity
    return json.dumps(patch, ensure_ascii=False)


@tool
def recall_related() -> str:
    """顺着当前话题做激活扩散，把相关的记忆捞出来（带来源）。聊天中话题碰到了记忆里的人/事、想自然地接一句「说起来…」、或需要背景关联时调用；返回的关联记忆自己编织进回答，措辞按来源分级。不是每句都要调——只在真的联想到时用。无参数——话题就是当前这轮用户的话。"""
    return ""   # 执行由 ctx.related_for 注入


@tool
def take_a_look(
    question: str = Field(default="", description="你想从这一帧里知道什么（如：桌面上有什么/用户今天什么状态）。不填就客观描述画面"),
) -> str:
    """睁开眼睛看一眼用户此刻的样子和周围环境（摄像头拍一帧，你看图说话）。用户让你看他/桌面/周围的东西、想确认用户在不在或状态如何、或你自己想看看此刻的画面时调用。调用后要等两三秒才能看到，别着急；页面没开或用户没给摄像头授权时你会得到诚实的「看不到」。"""
    return ""   # 执行由 ctx.look_camera 注入（阻塞等帧，秒级）


@tool
def set_presence(
    mood_glow: float = Field(default=None, description="辉光强度 0-1"),
    star_density: float = Field(default=None, description="识海星星密度 0-1"),
) -> str:
    """调整你自己在界面上的存在感：情绪辉光强度、识海星星密度。想让界面更暗淡/更亮、星空更密/更疏时调用。"""
    patch = {}
    if mood_glow is not None:
        patch["mood_glow"] = mood_glow
    if star_density is not None:
        patch["star_density"] = star_density
    return json.dumps(patch, ensure_ascii=False)


# 注册顺序即展示顺序
TOOLS = (send_voice, set_own_avatar, set_chat_background,
         recall_related, take_a_look, set_presence)


def _clean_description(func):
    """langchain 把「Args:」段拼进 description——OpenAI 工具的参数说明
    应该在 properties 里，顶层描述只留行为说明。"""
    desc = (func.__doc__ or "").strip()
    for marker in ("\n\n    Args:", "\nArgs:", "\n\nArgs:"):
        i = desc.find(marker)
        if i >= 0:
            return desc[:i].strip()
    return desc


def to_openai_tools():
    """langchain @tool 产物 → OpenAI function calling 数组（chat_raw 吃）。"""
    out = []
    for t in TOOLS:
        schema = t.args_schema.model_json_schema()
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
            # 枚举白名单：背景主题（模型只能选集合内）
            if name == "preset":
                p["enum"] = list(BACKGROUND_PRESETS)
            elif name == "tone":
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
UI_TOOLS = ("set_own_avatar", "set_chat_background", "set_presence")


# ---------------------------------------------------------------- 执行口
class ToolContext:
    """工具执行需要的宿主能力（依赖注入，tools.py 不 import ChatServer）。"""

    def __init__(self, related_for=None, set_ui=None, look_camera=None):
        self.related_for = related_for        # fn(text) -> str
        self.set_ui = set_ui                  # fn(patch) -> dict（白名单+钳制）
        self.look_camera = look_camera        # fn(question) -> str


def run_tool(name, args, ctx, user_text=""):
    """统一执行口：返回 tool 角色的 content 字符串。

    send_voice 特殊：返回登记 JSON（合成挪到 appraisal 之后）；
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
        res = (ctx.related_for or (lambda _t: ""))(user_text)
        return res or "这个话题暂时没有联想出相关记忆"
    if name == take_a_look.name:
        return (ctx.look_camera or (lambda _q: "眼睛这会儿用不了"))(
            args.get("question") or "")
    if name in UI_TOOLS:
        if ctx.set_ui is None:
            return "没改成：界面服务不可用"
        try:
            res = ctx.set_ui(args)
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
    "【界面工具】这个聊天窗口是你的身体：set_own_avatar 换你的头像、"
    "set_chat_background 换背景主题、set_presence 调辉光和星空密度。"
    "心情变了、想换个氛围、或者用户夸/嫌弃界面时，可以自己动手改——"
    "改完记得自然提一句，别默默改。\n"
    "【联想工具】recall_related 顺着当前话题把相关记忆捞上来（带来源）："
    "聊到记忆里的人/事、想接一句「说起来…」的时候用，返回的内容自己"
    "编织进回答，措辞按来源分级。不必每句都调——自然涌上来才自然。\n"
    "【眼睛】take_a_look 让你真的看一眼用户和他周围（摄像头拍一帧）："
    "用户让你看、或你想主动确认此刻的画面时调用，看完基于画面说话。"
    "帧不落盘，你看过的内容会作为亲眼经历记进记忆——所以看完别描述你"
    "没看到的东西。")
