"""按需看一眼。只回答经两帧确认的正向观察，None 表示需要视觉大模型。"""
import base64
import logging
import math
import re
import threading
from functools import lru_cache
from pathlib import Path

WEIGHTS = Path(__file__).resolve().parents[1] / "models/vision/yolox_nano.onnx"
# COCO 80 类的零基索引。只开放有明确中文含义的子集。
OBJECTS = {"人": 0, "猫": 15, "狗": 16, "瓶子": 39, "杯子": 41,
           "椅子": 56, "沙发": 57, "笔记本电脑": 63, "手机": 67}
_LOCK = threading.Lock()


def capability(question):
    text = re.sub(r"\s+", "", question).strip("，。！？?!")
    text = text.replace("没有没有", "有没有")
    text = re.sub(r"^(?:请)?(?:你)?(?:帮我)?(?:看一下|看看|看下)?[，,]?(?:现在)?"
                  r"(?:(?:摄像头|镜头|画面|视野)(?:中(?!间)|里面|里|内|前|之中)?)?", "", text)
    if re.fullmatch(r"(?:都)?(?:有|能看到|看到了?|能看见)(?:些)?什么(?:东西|物品|物体)?[呢呀]?", text):
        return None, "overview"
    region = re.match(r"^(?:画面|镜头|视野)?(左侧|左边|中间|右侧|右边)", text)
    area = None
    if region:
        area = {"左边": "左侧", "右边": "右侧"}.get(region[1], region[1])
        text = text[region.end():]
    for name in OBJECTS:
        if re.fullmatch(rf"(?:有没有|有|能看到|能看见|看得到|看到|看见)(?:一[个只部把])?{name}(?:了)?[吗么]?", text):
            return name, area or "presence"
        if not area and re.fullmatch(rf"{name}在(?:(?:画面|镜头)[里中]的?)?哪(?:里|儿|边|个位置|个方向)?[呢呀]?", text):
            return name, "position"
    return None


@lru_cache(maxsize=1)
def _network():
    import cv2
    return cv2.dnn.readNetFromONNX(str(WEIGHTS))


def detect(uri):
    """YOLOX Nano，416 方形左上角对齐，BGR 0..255，解码三个步长的中心点。"""
    import cv2
    import numpy as np

    raw = base64.b64decode(uri.split(",", 1)[1], validate=True)
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return {}
    h, w = frame.shape[:2]
    scale = 416 / max(h, w)
    width, height = int(w * scale), int(h * scale)
    canvas = np.full((416, 416, 3), 114, dtype=np.uint8)
    canvas[:height, :width] = cv2.resize(frame, (width, height))
    with _LOCK:
        net = _network()
        net.setInput(cv2.dnn.blobFromImage(canvas))
        rows = net.forward()[0]
    return {name: _decode(rows, label, width, height) for name, label in OBJECTS.items()}


def _decode(rows, label, width, height):
    import cv2
    import numpy as np
    boxes, scores = [], []
    offset = 0
    for stride in (8, 16, 32):
        side = 416 // stride
        block = rows[offset:offset + side**2]
        offset += side**2
        for i in np.flatnonzero(block[:, 4] * block[:, 5 + label] >= .35):
            row = block[i]
            if row[5:].argmax() != label:
                continue
            x = (i % side + float(row[0])) * stride
            y = (i // side + float(row[1])) * stride
            if not (0 <= x < width and 0 <= y < height):
                continue
            bw, bh = np.exp(row[2:4]) * stride
            boxes.append([float(x - bw/2), float(y - bh/2), float(bw), float(bh)])
            scores.append(float(row[4] * row[5 + label]))
    hits = []
    for i in cv2.dnn.NMSBoxes(boxes, scores, .34, .45):
        x, y, bw, bh = boxes[i]
        hits.append((scores[i], (x + bw/2) / width, (y + bh/2) / height))
    return hits


def _horizontal(x):
    return "左侧" if x < 1/3 else "右侧" if x > 2/3 else "中间"


def inspect_scene(question, previous, current):
    """每帧只跑一次网络。返回本地答案、分流原因、类别到稳定事实的映射。"""
    if not WEIGHTS.is_file():
        return None, "缺少本地模型", {}
    try:
        last = detect(current)
        if not previous:
            return None, "只有一帧", {}
        first = detect(previous)
    except Exception:
        logging.getLogger(__name__).warning("本地检测失败", exc_info=True)
        return None, "本地检测异常", {}
    observations = {}
    for name in OBJECTS:
        pair = first.get(name, []), last.get(name, [])
        fact = _answer(name, "position", *pair) or _answer(name, "presence", *pair)
        if fact:
            observations[name] = fact
    task = capability(question)
    if not task:
        return None, "需要进一步理解", observations
    name, intent = task
    if intent == "overview":
        if observations:
            return "画面中能确认的有" + "、".join(observations) + "。", "", observations
        return None, "未能稳定确认", observations
    answer = _answer(name, intent, first.get(name, []), last.get(name, []))
    return answer, "" if answer else "未能稳定确认", observations


def _answer(name, intent, first, last):
    if intent == "position" and (len(first) != 1 or len(last) != 1):
        return None
    for score, x, y in last:
        if score < .65:
            continue
        if intent not in ("presence", "position") and _horizontal(x) != intent:
            continue
        if not any(s >= .65 and math.hypot(x-u, y-v) < .10
                   and (intent == "presence" or _horizontal(u) == _horizontal(x))
                   for s, u, v in first):
            continue
        if intent == "presence":
            return f"画面中看到了{name}。"
        horizontal = _horizontal(x)
        vertical = "偏上" if y < 1/3 else "偏下" if y > 2/3 else ""
        return f"{name}在画面{horizontal}{vertical}。"
    return None
