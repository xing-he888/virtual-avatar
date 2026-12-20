"""中文语音动作意图解析。

仅使用标准库。``parse(text)`` 对中文短指令做严格整句匹配，
返回 ``forward`` / ``back`` / ``left`` / ``right`` / ``stop`` 之一，
无法识别、含否定或问句时返回 ``None``。
"""

import re

# 命令到动作的映射（按长度降序，保证长命令优先匹配）
_COMMANDS = (
    ("向前走", "forward"),
    ("往后退", "back"),
    ("向左转", "left"),
    ("向右转", "right"),
    ("前进", "forward"),
    ("后退", "back"),
    ("左转", "left"),
    ("右转", "right"),
    ("停止", "stop"),
    ("停下", "stop"),
    ("停", "stop"),
)

_COMMAND_TO_ACTION = dict(_COMMANDS)

# 可选标点：不含问号（？/ ?），因此问句一律不匹配。
_PUNCT = r"[。！!，,、~～\s]*"
_COMMAND_PATTERN = "|".join(re.escape(cmd) for cmd, _ in _COMMANDS)

# 结构： [称呼] [标点] [请] [标点] 命令 [一下] [标点]
# 严格整句匹配由 fullmatch 保证；否定词（不/别/不要…）与疑问词（吗/呢…）
# 均不在语法内，故不会被接受。
_PATTERN = re.compile(
    r"(?:小星|瓦力|小新|小心)?"
    + _PUNCT
    + r"请?"
    + _PUNCT
    + r"(" + _COMMAND_PATTERN + r")"
    + r"(?:一下)?"
    + _PUNCT
)


def parse(text):
    """把中文短指令解析为动作字符串。

    :param text: 待解析的文本。
    :return: ``forward`` / ``back`` / ``left`` / ``right`` / ``stop``，或 ``None``。
    """
    if not isinstance(text, str):
        return None
    match = _PATTERN.fullmatch(text.strip())
    if match is None:
        return None
    return _COMMAND_TO_ACTION.get(match.group(1))
