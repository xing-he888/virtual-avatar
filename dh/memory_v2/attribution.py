"""单句归因指认。只接受说话人直接断言，返回原文中的原因、被排除项和结果。"""
from __future__ import annotations

import re
from typing import NamedTuple


class Revision(NamedTuple):
    cause: str
    excluded: str
    # None 表示两者无关，空串表示省略结果，需要从已有图谱消歧。
    effect: str | None


_UNCERTAIN = re.compile(
    r'[?？“”「」『』"：:。！!；;]|吗|呢|吧|如果|假如|假设|(?<!主)要是|可能|或许|未必|'
    r'不一定|不确定|是不是|是否|难道|怎么|为什么|'
    r'认为|猜|好像|似乎|不代表|比如|举例|'
    r'不会是|不排除|也许|其实有|并非不|不是真的|(?:并非|不是|不算|并不)(?:无关|没有|没)|'
    r'说|提到|告诉|觉得|听到|转述|不相信|不认为|不见得|想问|请问|能否|恐怕|据称')
_PART = r'[\w·]{1,20}'
_DENIAL = re.compile(
    rf'(?:其实|原来)?(?P<a>{_PART}?)(?:和|跟|与)(?P<b>{_PART}?)'
    r'(?:之间)?(?:根本|完全|真的|压根|一点|并)?(?:就|都|也)?(?:没有关系|没关系|无关|没有关联|没关联|关系都没有|关系也没有)')
_FORWARD = re.compile(
    rf'(?P<state>[\w·]{{0,20}}?)[，,]?(?:主要|其实|完全|更多)?是?因为(?P<a>{_PART}?)[，,]?'
    rf'(?:而|并)?(?:不是|并非)因为(?P<b>{_PART})')
_REVERSE = re.compile(
    rf'(?P<state>[\w·]{{0,20}}?)[，,]?(?:并)?不是因为(?P<b>{_PART}?)[，,]?'
    rf'(?:而是|是|主要是)因为(?P<a>{_PART})')


def clean(text):
    s = re.sub(r'\s+', '', text).rstrip('。！!，,呀啊')
    if not s or len(s) > 96 or _UNCERTAIN.search(s):
        return ''
    return s


def candidate(text):
    """疑似纠正、提问也不作为普通共现强化证据。"""
    return bool(re.search(r'没(?:有)?(?:关系|关联)|关系[都也]没有|无关|不是因为|并非因为|而非|而不是', text))


def parse(text):
    s = clean(text)
    if not s:
        return None
    for pattern in (_FORWARD, _REVERSE, _DENIAL):
        m = pattern.fullmatch(s)
        if m:
            a, b = m['a'], m['b']
            if a == b or any(re.search(r'因为|但是|或者|不是|并不|和|跟|与', x) for x in (a, b)):
                return None
            state = m.groupdict().get('state')
            if state in ('我', '其实', '这', '那', '这个', '这次', '这件事'):
                state = ''
            if state and re.search(r'因为|并非|不是|没有', state):
                return None
            return Revision(a, b, state)
    return None


def from_model(text, data):
    """更自由的表达允许模型划分短语，正反方向和原文证据由本地复核。"""
    s = clean(text)
    if not s or not isinstance(data, dict):
        return None
    pairs = [data.get(k) for k in ('boost', 'weaken')]
    if not all(isinstance(p, list) and len(p) == 2 and
               all(isinstance(x, str) and 0 < len(x) <= 20 and x in s for x in p)
               for p in pairs):
        return None
    (a, state), (b, other) = pairs
    if state != other or len({a, b, state}) != 3:
        return None
    # 模型只负责选择原句中的跨度，不能交换两个原因或从其他轮补全。
    parts = re.split(r'而不是|而非|并非因为|不是因为', s)
    if len(parts) != 2:
        return None
    positive, negative = parts
    # “多亏 A 才有结果”和“结果多亏 A”都可接受，但不能互换原因与结果。
    trigger = re.search(r'因为|靠的是|多亏|得益于|归功于|让我|使我|原因是|源于', positive)
    if not trigger:
        return None
    if trigger.group() in ('让我', '使我'):
        direction = a in positive[:trigger.start()] and state in positive[trigger.end():]
    else:
        direction = a in positive[trigger.end():] and (
            state in positive[:trigger.start()] or positive.find(state) >= positive.find(a) + len(a))
    if (direction and b in negative
            and a not in negative and b not in positive
            and not re.search(r'不是|并非|不靠|没有|并不', positive)):
        return Revision(a, b, state)
    return None
