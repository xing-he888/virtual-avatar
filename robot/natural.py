from __future__ import annotations

import math
import re

MAX_STEPS = 4
LIMITS = {"forward": math.inf, "back": math.inf, "left": 360.0, "right": 360.0}
_PAIRS = (
    "０0１1２2３3４4５5６6７7８8９9．."
    "〇零壹一貳二贰二兩两倆两叁三參三肆四伍五陸六柒七捌八玖九拾十佰百仟千"
    "請请幫帮煩烦勞劳駕驾謝谢給给讓让們们這这裡里裏里邊边兒儿點点個个來来"
    "進进後后轉转彎弯頭头調调迴回動动剎刹煞刹車车馬马趕赶緊紧輕轻開开駛驶"
    "衝冲沖冲繞绕擺摆側侧邁迈復复複复繼继續续剛刚纔才執执試试週周釐厘著着並并還还"
    "嗎吗喲哟喔哦囉啰嚕噜唄呗噠哒吶呐誒诶欸诶"
    "別别彆别沒没無无絕绝萬万會会該该應应問问麼么麽么誰谁幾几為为甚什"
    "說说講讲寫写讀读聽听稱称謂谓譯译釋释記记錄录題题詞词語语設设覺觉"
    "願愿許许對对錯错經经過过時时準准備备結结遠远長长寬宽當当須须與与"
    "將将體体處处離离罷罢機机寶宝貝贝學学夥伙隻只暫暂隨随卻却關关號号託托"
)
_T2S = str.maketrans(dict(zip(_PAIRS[::2], _PAIRS[1::2])))
_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_DIST_U = {"米": 1.0, "公尺": 1.0, "m": 1.0, "分米": 0.1, "dm": 0.1, "厘米": 0.01, "公分": 0.01, "cm": 0.01, "毫米": 0.001, "mm": 0.001, "千米": 1000.0, "公里": 1000.0, "km": 1000.0, "步": 0.45}
_ANG_U = {"度": 1.0, "°": 1.0, "deg": 1.0, "圈": 360.0, "周": 360.0, "直角": 90.0, "平角": 180.0}

_WAKE = r"(?:小星|小新|星星|星宝|瓦力|小瓦|机器人|小机器人|小车|小助手|助手|小宝|宝贝)"
_WAKE_HEAD_RE = re.compile(rf"^(?:(?:(?:嗨|嘿|喂|哎|诶|哈喽|你好)[，,\s]*)?{_WAKE}(?:[，,\s]*你好)?[，,：:\s!！]*|(?:嗨|嘿|喂|哎|诶|哈喽|你好)[，,\s]+)")
_WAKE_TAIL_RE = re.compile(rf"[，,\s]+{_WAKE}[吧呀啊啦哦哈!！。]*$")
_POLITE_HEAD_RE = re.compile(r"^(?:(?:请帮我|请帮忙|请给我|请你|请|麻烦帮我|麻烦给我|麻烦你|麻烦|劳驾你|劳驾|拜托你|拜托|帮我|帮忙|给我|辛苦你|辛苦|你)[，,\s]*)+")
_POLITE_TAIL_RE = re.compile(r"[，,\s]*(?:谢谢你?|多谢|感谢|辛苦了)[吧呀啊啦哦哈!！。]*$")
_REJECT_RE = re.compile(r'["\'“”‘’「」『』《》`()（）\[\]【】?？:：]|[不别没无勿莫非未否禁免吗呢谁哪几啥]|取消|算了|放弃|怎么|为何|为什|什么|多少|是否|还是|能否|可否|比如|例如|举例|假设|如果|假如|听说|他说|她说|你说|我说|意思是')
_CONN = r"(?:紧接着|接着|随后|然后|之后|以后|最后|并且|而且|完了|完后)"
_SPLIT_PUNC_RE = re.compile(rf"[，,、；;。!！]+\s*(?:(?:{_CONN}(?:[，,\s]*再(?!来|做|执行|试|重复))?)|(?:再(?!来|做|执行|试|重复)|并|且))?[，,、；;\s]*")
_SPLIT_WORD_RE = re.compile(rf"(?:{_CONN}(?:再(?!来|做|执行|试|重复))?|(?!^)(?:再(?!来|做|执行|试|重复)|并|且))")
_SPLIT_REP_RE = re.compile(r"(?!^)(?=再来|再做|再执行|再试|再重复)")

_TEN_RE = re.compile(r"^([二三四五六七八九])?十([一二三四五六七八九])?$")
_HUN_RE = re.compile(r"^([一二两三四五六七八九])百(?:零([一二三四五六七八九])|([一二三四五六七八九])(?:十([一二三四五六七八九])?)?)?$")
_ADV = r"(?:慢慢|缓缓|快速|快点|快|原地|直接|立即|马上|继续)"
_SADV = r"(?:稍微|稍稍|略微|略|轻轻|微微|微)"
_SMALL_ARG_RE = re.compile(r"^(?:一点点|一点儿|一点|一丢丢|一丁点|少许|些许)$")
_REPEAT_RE = re.compile(r"^(?:(?:照|按)?刚才(?:那个|的)?)?(?:(?:再来|再做|再执行|再试|再重复|重复|重来)(?:(.+?)(?:次|遍|回)|(?:一|个)?下)|(?:重复|重来|继续刚才(?:的|那个)?|同上))$")
_STOP_RE = re.compile(r"^(?:(?:马上|立刻|立即|赶紧|赶快|快点|快|现在|原地|紧急|直接)+)?(?:停下来|停下|停止|停住|暂停|急停|刹车|刹住|站住|定住|停一停|停一下|停)$")
_UTURN_RE = re.compile(rf"^(?:{_ADV}*)?(?:(?:(?:往|向|朝)?(左|右|逆时针|顺时针)(?:边|侧)?(?:掉头|调头))|(?:掉头|调头|回头|向后转|往后转|转身|转个身))(?:一下)?$")
_FULLTURN_RE = re.compile(rf"^(?:{_ADV}*)?(?:转|旋转)(?:一下)?(半圈|半周|一圈|一周|个圈|圈|360度|360°|三百六十度|三百六度)$")
_TURN_RE = re.compile(rf"^(?P<pre>(?:{_ADV}|{_SADV})*)?(?:(?:往|向|朝)?(?P<d1>正?左|正?右|逆时针|顺时针)(?:边|侧|面|方)?(?P<mid>{_SADV})?(?P<v1>转弯|转向|转一转|转转|拐弯|拐一拐|拐拐|旋转|偏转|微调|转个弯|拐个弯|转|拐|偏|扭|摆|绕)|(?P<v2>转|拐)(?P<d2>左|右)(?:边)?)(?:一下子|一下|下)?(?P<arg>.*)$")
_TURN_SHORT_RE = re.compile(rf"^(?:{_ADV}|{_SADV})*(?:往|向|朝)?(正?左|正?右|逆时针|顺时针)(?:边|侧|面|方)?(.+)$")
_FWD_RE = re.compile(rf"^(?P<pre>(?:{_ADV}|{_SADV})*)?(?:(?:往|向|朝)?正?前(?:面|方|边)?(?P<mid>{_SADV})?(?P<v1>前进|前行|移动|挪动|挪一挪|挪挪|移一移|移移|走一走|走走|开一开|滑行|推进|微调|走|行|进|移|挪|开|驶|冲|滑|迈|跨)|(?P<v2>前进|前行|直走|直行|前移|前挪))(?:一下子|一下|下)?(?P<arg>.*)$")
_BACK_RE = re.compile(rf"^(?P<pre>(?:{_ADV}|{_SADV})*)?(?:(?:往|向|朝)?正?后(?:面|方|边)?(?P<mid>{_SADV})?(?P<v1>后退|倒退|倒车|倒行|移动|挪动|挪一挪|挪挪|移一移|移移|退一退|退退|倒一倒|倒倒|微调|退|倒|走|移|挪|开|驶|撤)|(?P<v2>后退|倒退|倒车|倒行|退后|撤退|后撤|后移|后挪|退一退|退退|倒一倒|倒倒|退|倒(?=.+)))(?:一下子|一下|下)?(?P<arg>.*)$")
_DIR_SHORT_RE = re.compile(rf"^(?:{_ADV}|{_SADV})*(?:往|向|朝)正?(前|后)(?:面|方|边)?(.+)$")


def _valid_action(prev: object) -> tuple[str, float] | None:
    if not isinstance(prev, (tuple, list)) or len(prev) != 2:
        return None
    act, val = prev
    if not isinstance(act, str) or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    val = round(float(val), 6)
    if act == "stop":
        return ("stop", 0.0) if val == 0.0 else None
    return (act, val) if act in LIMITS and 0.0 < val <= LIMITS[act] else None


def _cn_int(s: str) -> int | None:
    if not s:
        return None
    if s in _DIGITS:
        return _DIGITS[s]
    if m := _TEN_RE.fullmatch(s):
        return (_DIGITS[m[1]] if m[1] else 1) * 10 + (_DIGITS[m[2]] if m[2] else 0)
    if m := _HUN_RE.fullmatch(s):
        return _DIGITS[m[1]] * 100 + (_DIGITS[m[2]] if m[2] else (_DIGITS[m[3]] * 10 + (_DIGITS[m[4]] if m[4] else 0) if m[3] else 0))
    if "千" in s and s.count("千") == 1:
        a, b = s.split("千")
        if a not in _DIGITS or a == "零":
            return None
        if not b:
            return _DIGITS[a] * 1000
        if b in _DIGITS and b != "零":
            return _DIGITS[a] * 1000 + _DIGITS[b] * 100
        if b.startswith("零") and len(b) > 1 and not b.startswith("零零"):
            rem = _cn_int(b[1:])
            return _DIGITS[a] * 1000 + rem if rem is not None and 0 < rem < 100 else None
        if "百" in b and (rem := _cn_int(b)) is not None:
            return _DIGITS[a] * 1000 + rem
    return None


def _parse_int(s: str) -> int | None:
    return int(s) if re.fullmatch(r"\d+", s) else _cn_int(s)


def _parse_num(s: str) -> float | None:
    if not s:
        return None
    if s in ("半", "一半"):
        return 0.5
    if (m := re.fullmatch(r"(.+?)个半", s)) and (v := _parse_int(m[1])) is not None and v > 0:
        return v + 0.5
    if "分之" in s:
        a, b = s.split("分之", 1)
        den, num = _parse_int(a), _parse_int(b)
        return num / den if den and num and den > 0 and num > 0 else None
    if "/" in s:
        a, b = s.split("/", 1)
        num, den = _parse_int(a), _parse_int(b)
        return num / den if den and num and den > 0 and num > 0 else None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    if "点" in s:
        a, b = s.split("点", 1)
        whole = _parse_int(a)
        if whole is None or not b or not all(c in _DIGITS or c.isdigit() for c in b):
            return None
        return float(f"{whole}.{''.join(str(_DIGITS[c]) if c in _DIGITS else c for c in b)}")
    v = _cn_int(s)
    return float(v) if v is not None else None


def _parse_dist(s: str) -> float | None:
    s = s[1:] if s.startswith("个") else s
    val: float | None = None
    if m := re.fullmatch(r"(.+?)(?:米|公尺|m)(.+?)(分米|dm|厘米|公分|cm|毫米|mm)", s):
        v1, v2 = _parse_int(m[1]), _parse_num(m[2])
        if v1 is not None and v2 is not None and v1 >= 0 and 0 < v2 * _DIST_U[m[3]] < 1.0:
            val = v1 + v2 * _DIST_U[m[3]]
    elif m := re.fullmatch(r"(.+?)(米|公尺|m|步)半", s):
        if (v := _parse_int(m[1])) is not None and v > 0:
            val = (v + 0.5) * _DIST_U[m[2]]
    elif m := re.fullmatch(r"(.+?)(?:米|公尺|m)([零一二三四五六七八九0-9]{1,2})", s):
        if (v := _parse_int(m[1])) is not None and v > 0:
            frac = "".join(str(_DIGITS[c]) if c in _DIGITS else c for c in m[2])
            val = float(f"{v}.{frac}")
    elif m := re.fullmatch(r"(.+?)(分米|厘米|公分|毫米|千米|公里|公尺|米|步|dm|cm|mm|km|m)", s):
        if (v := _parse_num(m[1])) is not None:
            val = v * _DIST_U[m[2]]
    return round(val, 6) if val is not None and math.isfinite(val) and val > 0.0 else None


def _parse_angle(s: str) -> float | None:
    s = s[1:] if s.startswith("个") else s
    val: float | None = None
    if s in ("圈", "周", "直角", "平角"):
        val = _ANG_U[s]
    elif m := re.fullmatch(r"(.+?)(圈|周|直角)半", s):
        if (v := _parse_int(m[1])) is not None and v > 0:
            val = (v + 0.5) * _ANG_U[m[2]]
    elif m := re.fullmatch(r"(.+?)(?:个)?(度|°|deg|圈|周|直角|平角)", s):
        if (v := _parse_num(m[1])) is not None:
            val = v * _ANG_U[m[2]]
    return round(val, 6) if val is not None and math.isfinite(val) and 0.0 < val <= 360.0 else None


def _parse_clause(clause: str, last: tuple[str, float] | None) -> list[tuple[str, float]] | None:
    c = re.sub(r"[吧呀啊啦哦哈呗嘛呐哟]+$", "", _POLITE_HEAD_RE.sub("", clause))
    c = c[1:] if c.startswith("先") else c
    if m := _REPEAT_RE.fullmatch(c):
        cnt = _parse_int(m[1]) if m[1] else 1
        return [last] * cnt if last and cnt is not None and 1 <= cnt <= MAX_STEPS else None
    c = c[1:] if c.startswith("再") else c
    if not c:
        return None
    if _STOP_RE.fullmatch(c):
        return [("stop", 0.0)]
    if m := _UTURN_RE.fullmatch(c):
        return [("right" if m[1] in ("右", "顺时针") else "left", 180.0)]
    if m := _FULLTURN_RE.fullmatch(c):
        return [("left", 180.0 if "半" in m[1] else 360.0)]
    if m := _TURN_RE.fullmatch(c):
        act = "left" if (m["d1"] or m["d2"]) in ("左", "正左", "逆时针") else "right"
        arg, small = m["arg"], bool(m["mid"] or m["v1"] == "微调" or (m["pre"] and re.search(_SADV, m["pre"])))
        deg = (15.0 if _SMALL_ARG_RE.fullmatch(arg) else _parse_angle(arg)) if arg else (15.0 if small else 90.0)
        return [(act, deg)] if deg is not None else None
    if (m := _TURN_SHORT_RE.fullmatch(c)) and (deg := _parse_angle(m[2])) is not None:
        return [("left" if m[1] in ("左", "正左", "逆时针") else "right", deg)]
    for act, pat in (("forward", _FWD_RE), ("back", _BACK_RE)):
        if m := pat.fullmatch(c):
            arg, verb = m["arg"], m["v1"] or m["v2"]
            small = bool(m["mid"] or verb in ("挪", "挪动", "挪一挪", "挪挪", "前挪", "后挪", "微调") or (m["pre"] and re.search(_SADV, m["pre"])))
            dist = (0.15 if _SMALL_ARG_RE.fullmatch(arg) else _parse_dist(arg)) if arg else (0.15 if small else 0.45)
            return [(act, dist)] if dist is not None else None
    if m := _DIR_SHORT_RE.fullmatch(c):
        dist = 0.15 if _SMALL_ARG_RE.fullmatch(m[2]) else _parse_dist(m[2])
        return [("forward" if m[1] == "前" else "back", dist)] if dist is not None else None
    return None


def plan(text: str, previous: tuple[str, float] | None = None) -> list[tuple[str, float]]:
    if not isinstance(text, str) or len(text)>120:
        return []
    s = text.strip().translate(_T2S).lower().rstrip("，,").replace("里米", "厘米")
    if not s:
        return []
    s = _WAKE_HEAD_RE.sub("", s, count=1)
    if _REJECT_RE.search(s):
        return []
    s = re.sub(r"[，, ]*(?:让我看个|让我看看|给我看看|让我看一下)[。！!]*$", "", s)
    for _ in range(3):
        s = _POLITE_TAIL_RE.sub("", _WAKE_TAIL_RE.sub("", re.sub(r"[。!！]+$", "", s.strip())))
    s = re.sub(r"(?<![0-9.])\s+|\s+(?![0-9.])", "", _POLITE_HEAD_RE.sub("", s))
    if not s:
        return []
    clauses: list[str] = []
    for part in _SPLIT_PUNC_RE.split(s):
        if not part:
            return []
        for sub in _SPLIT_WORD_RE.split(_POLITE_HEAD_RE.sub("", part)):
            if not sub:
                return []
            clauses.extend(_SPLIT_REP_RE.split(sub))
    if not clauses or len(clauses) > MAX_STEPS:
        return []
    result, last = [], _valid_action(previous)
    for clause in clauses:
        steps = _parse_clause(clause, last)
        if not steps or len(result) + len(steps) > MAX_STEPS:
            return []
        result.extend(steps)
        last = steps[-1]
    return result
