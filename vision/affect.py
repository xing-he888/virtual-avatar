"""本地取景的情绪评价。只使用两帧都确认的类别，不推断身份或意图。"""
import json
from dh.limbic.emotion import Appraisal

KEY = "camera_last_seen_v1"
QUIET_SECONDS = 60
RECOVERY_SECONDS = 1800


def observe(dh, categories, now, *, evaluate=True):
    """在原有观察事务内调用。每类只保存最后出现的时间，整幅图最多一次刺激。"""
    if not categories:
        return None
    recent = json.loads(dh.store.get_meta(KEY) or "{}")
    fresh = {}
    for name in categories:
        gap = now - recent.get(name, now - RECOVERY_SECONDS)
        recent[name] = now
        if gap > QUIET_SECONDS:
            fresh[name] = min(1., (gap - QUIET_SECONDS) / (RECOVERY_SECONDS - QUIET_SECONDS))
    dh.store.set_meta(KEY, json.dumps(recent, ensure_ascii=False))
    if not evaluate or not fresh:
        return None

    traits = dh.growth.traits.get()
    # 开放性调节对新事物的关注，外向性只影响新出现的人。多人多物不叠加。
    interest = max(weight * (.20 + .06 * traits["O"] +
                   (.05 * (1 + traits["E"]) if name == "人" else 0.))
                   for name, weight in fresh.items())
    if interest < .02:
        return None
    return Appraisal(novelty=.55, goal_relevance=interest)
