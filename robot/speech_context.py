"""Conservative corrections for Mandarin speech, before memory ingestion."""
import re

from wake import is_control_intent

# Only change an alias if its target was heard recently AND the current clause fits.
# No free-form replacements learned from model output.
_TERMS = (
    ("平原湖", r"平原胡|平原壶|平园湖|平元湖", r"校区|校园|大学|学校"),
    ("教学区", r"教学曲|教雪区", r"校园|校区|教室|上课|图书馆"),
    ("图书馆", r"图书管|图叔馆|图书官", r"开门|闭馆|开放|关门"),
    ("行政楼", r"行正楼|行政喽", r"校区|校园|办公室|办公|图书馆"),
    ("咖啡", r"咖飞|咖非|卡啡", r"喝|杯|冲泡|拿铁|奶茶"),
    ("奶茶", r"奶查|乃茶", r"喝|杯|珍珠|咖啡"),
    ("人工智能", r"人工智嫩", r"模型|技术|机器人|情绪|发展"),
)
_PROTECTED = re.compile(
    r"我叫|名字|名叫|姓名|叫做|叫作|拼写|怎么写|同音|纠正|改成|不是|不要|别|不叫|"
    r"引号|[「」『』“”‘’《》\"']|继续走|复位|重置|转头|环顾|前往|移动|出发|去往|走到|开到"
)
_CHAT = re.compile(r"你觉得|你认为|陪我|聊聊|聊天|讲个|讲一个|听见|听到|怎么办|建议|推荐|为什么|如何|怎么才能")
_RECALL = re.compile(r"记得|记住|之前|上次|以前|昨天|说过|告诉过|电话|地址|生日|叫什么|喜欢什么")
_AUDIO_CHECK = re.compile(r"(?:你)?(?:现在)?(?:能|可以)?听(?:到|见)我(?:说话|的声音)?(?:了)?(?:吗|么)[？?。！!]*")


def correct_transcript(text, turns):
    if not turns or is_control_intent(text) or _PROTECTED.search(text):
        return text
    history = "\n".join(tuple(turns)[-3:])
    result = text
    for target, aliases, clue in _TERMS:
        if target not in history or not re.search(clue, text):
            continue
        for alias in re.finditer(aliases, text):
            if alias.group() not in history:
                result = result.replace(alias.group(), target)
    return text if is_control_intent(result) else result


def conversational_question(text):
    """Skip the extra remote fact parser only for clear conversational requests."""
    return bool(_CHAT.search(text) and not _RECALL.search(text))


def local_reply(text):
    # Known ASR confusions must never become a default-distance motion.
    if re.fullmatch(r"(?:请|帮我|你)?(?:往前走|向前走|前进|后退|往后走|向后走)(?:无弥|无米|五迷|五弥)[。！!]*", text.strip()):
        return "距离没听清，你想走多少米？"
    if _AUDIO_CHECK.fullmatch(text.strip()):
        return "听得见，你说吧。"
    return ""
