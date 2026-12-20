"""情绪调控的独立参数和纯函数。系数是可调的工程初值。"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Regulation:
    reversal: float = 0.75       # 反向刺激的最大阻尼
    ordinary_gain: float = 0.45  # 低意外事件的基础增益
    noise_limit: float = 0.035   # 每次自然步进的单维随机偏移上限
    memory_seconds: float = 120  # 记忆偏向的平滑时间常数
    memory_weight: float = 0.65  # 慢状态对检索的贡献
    mode_margin: float = 0.025   # 话语模式退出余量

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in (self.reversal, self.ordinary_gain,
                                          self.noise_limit, self.memory_weight)):
            raise ValueError("调控增益必须在 0 到 1 之间")
        if not (self.memory_seconds > 0 and 0 <= self.mode_margin < 0.075):
            raise ValueError("平滑时间须为正，模式迟滞区间不能重叠")

    def impulse(self, current, change, novelty):
        # 同向饱和，反向先缓和已有情绪。高意外事件可立即唤醒。
        gain = self.ordinary_gain + (1 - self.ordinary_gain) * novelty
        loss = 1 if current * change >= 0 else self.reversal
        return gain * change * (1 - loss * abs(current))

    def speech_mode(self, talk, pleasure, previous=None):
        """跨过进入线立即响应，回到退出线才恢复，允许强刺激跨档。"""
        h = self.mode_margin
        if talk < 0.30 + (h if previous == "defer" else 0):
            return "defer"
        t = h if previous == "terse" else 0
        if talk < 0.45 + t or pleasure < -0.55 + t:
            return "terse"
        e = h if previous == "elaborate" else 0
        if talk > 0.72 - e and pleasure > 0.25 - e:
            return "elaborate"
        return "normal"


DEFAULT = Regulation()
