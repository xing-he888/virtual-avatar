"""Pure wake-word, emergency-stop, echo-suppression, and conversation window logic.

Kept free of audio/MuJoCo/network imports so every edge case is directly unit-testable.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

# Canonical names + Whisper Chinese homophones (deliberately excludes bare "小心").
WAKE_ALIASES = r"(?:小星|小新|星星|星宝|晓星|小兴|瓦力|小瓦)"
_GREETING = r"(?:(?:嗨|嘿|喂|哎|诶|哈喽|你好|您好)[，,、\s！!]*)"
_PUNCT_RE = re.compile(r"[\s，,。！!？?、；;：:\"'“”‘’「」『』（）()\[\]【】~～·…—\-]+")
_STRIP_EDGE_RE = re.compile(r"^[\s，,。！!？?、；;：:~～·…—\-]+|[\s，,。！!？?、；;：:~～·…—\-]+$")

_WAKE_PREFIX_RE = re.compile(
    rf"^(?:{_GREETING})?{WAKE_ALIASES}"
    r"(?:[，,、\s！!]*(?:你好|您好))?"
    r"(?:[，,、：:\s！!。？?]+|$|(?=(?:在吗|在不在|在呢|往前|向前|往后|向后|往左|向左|往右|向右|"
    r"前进|后退|左转|右转|转弯|掉头|调头|转身|停|别动|站住|刹车|急停|暂停|快|请|帮我|给我)))"
)
_WAKE_ONLY_GREET_RE = re.compile(r"^(?:你好|您好|在吗|在不在|在呢|哈喽|嗨|嘿|喂)?$")
_WAKE_TAIL_RE = re.compile(rf"[，,、\s]+{WAKE_ALIASES}[吧呀啊啦哦哈！!。]*$")

_STOP_ITEM = r"(?:停下来|停下|停止|停住|急停|刹车|刹住|别动|不要动|不许动|站住|定住|暂停|停一停|停一下|停)"
_STOP_CORE = rf"{_STOP_ITEM}(?:[，,、\s！!]*{_STOP_ITEM})*"
_STOP_PREFIX = rf"^(?:(?:{_GREETING})?{WAKE_ALIASES}[，,、\s！!]*)?(?:好的|好|嗯|啊|行|对|请|帮我|给我|你|快点|快|赶紧|赶快|马上|立刻|立即|现在|原地|紧急|直接|[，,、\s！!])*"
_STOP_SUFFIX = rf"(?:[，,、\s！!]*{WAKE_ALIASES})?[啊呀啦吧哦哈！!。，,\s]*$"
_STOP_FULL_RE = re.compile(rf"{_STOP_PREFIX}{_STOP_CORE}{_STOP_SUFFIX}")
_STOP_REPEAT_NORM_RE = re.compile(r"^(?:好|好的|嗯|啊|行|对)?停{2,}[吧啊呀]*$")
_STOP_NEG_OR_META_RE = re.compile(
    r"(?:别停|不要停|不用停|不停|没停|不会停|停了吗|停没停|为什么停|怎么停|如果停|假设停|比如停|他说停|她说停|我说停|你说停|叫.*停)"
)

_SINGLE_CHAR_RUN_RE = re.compile(r"(.)\1{3,}")
_PHRASE_RUN_RE = re.compile(r"(.{2,4}?)\1{2,}")

# Action-echo helpers (used only inside the short post-TTS echo tail window).
_ECHO_DIST_RE = re.compile(r"([零一二两三四五六七八九十半\d]+(?:\.\d+)?)\s*(?:米|厘米|公分|分米|步|度)")
_ECHO_OPPOSITE_PAIRS = (("左", "右"), ("前", "后"), ("进", "退"))

_CTRL_VERB_RE = re.compile(
    r"(?:前进|前行|直走|直行|往前|向前|前移|前挪|后退|倒退|倒车|往后|向后|退后|后撤|后移|后挪|"
    r"左转|右转|转弯|转向|拐弯|掉头|调头|回头|转身|转个身|往左|向左|往右|向右|转左|转右|"
    r"逆时针|顺时针|转一圈|转半圈|挪一下|挪一挪|动一下|走一下|退一下|转一下|"
    r"刹车|刹住|急停|停下|停下来|停止|停住|别动|站住|暂停|"
    r"快点|快一点|加速|全速|跑起来|慢点|慢一点|减速|速度|"
    r"转头|抬头|回头|向左看|向右看|往左看|往右看|左右看|环顾|看四周|看左边|看右边|回正|"
    r"传送|回到|回去|复位|出生点|南门|向真楼|图书馆|"
    r"状态|进度|位置|在哪|剩多少|还要走多久|继续走|继续刚才|"
    r"监听|唤醒词|直听)"
)

# Common Whisper hallucinations on low-energy or silent Chinese audio.
_HALLUCINATION_EXACT = frozenset({
    "谢谢观看",
    "感谢观看",
    "字幕由amara.org社区提供",
    "请不吝点赞订阅转发打赏支持明镜与点点栏目",
    "谢谢大家",
    "点赞订阅",
    "优优独播剧场",
    "本期视频就到这里",
})

LISTEN_MODES = ("wake", "direct", "off")
SLEEP = "SLEEP"
ACTIVE = "ACTIVE"
OFF = "OFF"


def normalize_text(text: str) -> str:
    """Lowercase and strip whitespace/punctuation for matching."""
    if not isinstance(text, str):
        return ""
    return _PUNCT_RE.sub("", text).lower()


def collapse_repeats(text: str) -> str:
    """Collapse greedy Whisper repetition loops while keeping normal short repeats like 好好好."""
    if not isinstance(text, str) or not text:
        return ""
    out = _SINGLE_CHAR_RUN_RE.sub(r"\1", text)
    out = _PHRASE_RUN_RE.sub(r"\1", out)
    return out


def _has_dominant_repeat(norm: str) -> bool:
    """Detect repetition loops anywhere in the transcript covering >= 70% of length."""
    n = len(norm)
    if n >= 6 and len(set(norm)) == 1:
        return True
    if n < 8:
        return False
    covered = 0
    for m in _SINGLE_CHAR_RUN_RE.finditer(norm):
        covered += m.end() - m.start()
    for m in _PHRASE_RUN_RE.finditer(norm):
        covered += m.end() - m.start()
    return (covered / n) >= 0.7


def is_noise_transcript(
    text: str,
    *,
    no_speech_prob: float = 0.0,
    avg_logprob: float = 0.0,
    compression_ratio: float = 0.0,
) -> bool:
    """Reject empty, hallucinated, low-confidence, or highly repetitive Whisper outputs."""
    norm = normalize_text(text)
    if not norm:
        return True
    # Never filter out unambiguous or repeated emergency stops (e.g. "好停停停停...").
    if is_emergency_stop(text):
        return False
    if compression_ratio > 2.4:
        return True
    if avg_logprob < -1.0:
        return True
    if no_speech_prob > 0.6 and avg_logprob < -0.6:
        return True
    if norm in _HALLUCINATION_EXACT:
        return True
    if _has_dominant_repeat(norm):
        return True
    return False


def is_emergency_stop(text: str) -> bool:
    """Return True for unambiguous immediate stop commands (including repeated Whisper loops)."""
    if not isinstance(text, str):
        return False
    raw = text.strip()
    if not raw or _STOP_NEG_OR_META_RE.search(raw):
        return False
    if "?" in raw or "？" in raw:
        return False
    norm = normalize_text(raw)
    if _STOP_REPEAT_NORM_RE.fullmatch(norm):
        return True
    collapsed = collapse_repeats(raw)
    return bool(_STOP_FULL_RE.fullmatch(raw) or _STOP_FULL_RE.fullmatch(collapsed))


def is_control_intent(text: str) -> bool:
    """Detect whether text appears to contain a robot movement or stop request."""
    if not isinstance(text, str) or not text.strip():
        return False
    if is_emergency_stop(text):
        return True
    # A library opening-hours question is not a request to change spawn point.
    if re.search(r"图书馆(?:今天|明天)?(?:几点|什么时候)(?:开门|闭馆|开放|关门)", text):
        text = text.replace("图书馆", "")
    return bool(_CTRL_VERB_RE.search(text))


def parse_wake(text: str) -> tuple[bool, str]:
    """Check leading wake word and strip it.

    Returns ``(woken, remainder)``:
    - ``("小星")`` -> ``(True, "")``
    - ``("小星，往前走半米")`` -> ``(True, "往前走半米")``
    - ``("今天天气不错")`` -> ``(False, "")``
    """
    if not isinstance(text, str):
        return False, ""
    raw = text.strip()
    if not raw:
        return False, ""
    match = _WAKE_PREFIX_RE.match(raw)
    if match:
        rest = _STRIP_EDGE_RE.sub("", raw[match.end():]).strip()
        if _WAKE_ONLY_GREET_RE.fullmatch(normalize_text(rest)):
            return True, ""
        return True, rest
    # Allow trailing wake word for direct short calls like "往前走半米，小星".
    tail = _WAKE_TAIL_RE.search(raw)
    if tail:
        rest = _STRIP_EDGE_RE.sub("", raw[: tail.start()]).strip()
        if rest:
            return True, rest
    return False, ""


def _char_bigrams(s: str) -> set[str]:
    if len(s) < 2:
        return {s} if s else set()
    return {s[i : i + 2] for i in range(len(s) - 1)}


def _is_action_echo(norm_in: str, norm_out: str) -> bool:
    """Catch partial action echoes like '先走两米吧' after '好，那我往前走两米'."""
    in_dists = set(_ECHO_DIST_RE.findall(norm_in))
    out_dists = set(_ECHO_DIST_RE.findall(norm_out))
    if not in_dists or not (in_dists & out_dists):
        return False
    # Never swallow an opposite direction command (e.g. user says 后退/左转 right after 前进/右转).
    for a, b in _ECHO_OPPOSITE_PAIRS:
        if (a in norm_in and b in norm_out and a not in norm_out) or (
            b in norm_in and a in norm_out and b not in norm_out
        ):
            return False
    for verb in ("走", "退", "转", "挪"):
        if verb in norm_in and verb in norm_out:
            return True
    return False


def is_echo(
    text: str,
    last_spoken: str,
    *,
    speaking: bool = False,
    since_end: float = 999.0,
    echo_window_s: float = 2.0,
) -> bool:
    """Detect whether transcript is likely the robot hearing its own TTS output.

    Never suppresses unambiguous emergency stops.
    """
    if not speaking and since_end > echo_window_s:
        return False
    if not text or not last_spoken:
        return False
    if is_emergency_stop(text):
        return False
    norm_in = normalize_text(text)
    norm_out = normalize_text(last_spoken)
    if not norm_in or not norm_out:
        return False
    # If the user explicitly starts with a wake word and adds a command, allow it.
    woken, rest = parse_wake(text)
    if woken and rest and normalize_text(rest) not in norm_out:
        return False
    if len(norm_in) >= 2 and norm_in in norm_out:
        return True
    if _is_action_echo(norm_in, norm_out):
        return True
    in_bg = _char_bigrams(norm_in)
    out_bg = _char_bigrams(norm_out)
    if not in_bg or not out_bg:
        return False
    overlap = len(in_bg & out_bg) / len(in_bg)
    return overlap >= 0.65


@dataclass(frozen=True)
class RouteEvent:
    kind: str       # "ignore" | "echo" | "stop" | "wake_ack" | "turn"
    text: str = ""
    woken: bool = False


class WakeSession:
    """State machine managing WAKE (SLEEP/ACTIVE), DIRECT, and OFF listen modes."""

    def __init__(self, mode: str = "wake", active_window_s: float = 15.0):
        self.mode = mode if mode in LISTEN_MODES else "wake"
        self.active_window_s = float(active_window_s)
        self.active_until = 0.0

    def cycle_mode(self) -> str:
        idx = LISTEN_MODES.index(self.mode)
        self.mode = LISTEN_MODES[(idx + 1) % len(LISTEN_MODES)]
        if self.mode != "wake":
            self.active_until = 0.0
        return self.mode

    def set_mode(self, mode: str) -> str:
        if mode not in LISTEN_MODES:
            raise ValueError(f"unknown listen mode: {mode}")
        self.mode = mode
        if mode != "wake":
            self.active_until = 0.0
        return self.mode

    def state(self, now: float | None = None) -> str:
        if self.mode == "off":
            return OFF
        if self.mode == "direct":
            return ACTIVE
        now = time.monotonic() if now is None else now
        return ACTIVE if now < self.active_until else SLEEP

    def remaining(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        if self.mode != "wake" or now >= self.active_until:
            return 0.0
        return self.active_until - now

    def activate(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.mode == "wake":
            self.active_until = now + self.active_window_s

    def sleep(self) -> None:
        self.active_until = 0.0

    def route_text(
        self,
        text: str,
        now: float | None = None,
        *,
        manual: bool = False,
        last_spoken: str = "",
        speaking: bool = False,
        since_end: float = 999.0,
        busy: bool = False,
    ) -> RouteEvent:
        """Route a decoded transcript according to current listen mode and state."""
        now = time.monotonic() if now is None else now
        raw = (text or "").strip()
        if not raw:
            return RouteEvent("ignore")

        # Manual push-to-talk (V) or synthetic demo bypasses wake gating.
        if not manual and is_echo(raw, last_spoken, speaking=speaking, since_end=since_end):
            return RouteEvent("echo", raw)

        if is_emergency_stop(raw):
            if self.mode == "wake":
                self.activate(now)
            return RouteEvent("stop", raw, woken=True)

        # Re-check emergency stop after stripping leading/trailing wake words (e.g. "停，小星").
        woken_pre, rest_pre = parse_wake(raw)
        if woken_pre and rest_pre and is_emergency_stop(rest_pre):
            if self.mode == "wake":
                self.activate(now)
            return RouteEvent("stop", rest_pre, woken=True)

        if manual or self.mode == "direct":
            woken, rest = woken_pre, rest_pre
            if woken and not rest:
                self.activate(now)
                return RouteEvent("wake_ack", "", woken=True)
            return RouteEvent("turn", rest if woken else raw, woken=woken)

        if self.mode == "off":
            return RouteEvent("ignore")

        # WAKE mode: check wake word first (always works for barge-in too).
        woken, rest = woken_pre, rest_pre
        if woken:
            self.activate(now)
            if not rest:
                return RouteEvent("wake_ack", "", woken=True)
            return RouteEvent("turn", rest, woken=True)

        # Ignore unaddressed background noise while speaking if not woken.
        if speaking:
            return RouteEvent("ignore")

        # Active continuous conversation window (don't expire while busy thinking/moving).
        if busy or now < self.active_until:
            self.activate(now)
            return RouteEvent("turn", raw, woken=False)

        return RouteEvent("ignore")
