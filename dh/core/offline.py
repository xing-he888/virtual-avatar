# -*- coding: utf-8 -*-
"""第 7 步（离线）：巩固 + 心智游移 [DESIGN §5.2 / 期 5]。

巩固做什么：
    - 把「同一件事」的说法聚到事件牌子上（写入时已做），离线时给多说法事件
      补齐槽位总结；
    - 「我是谁」的自我叙事只在这里改，且极慢（需强烈/重复事件）；
    - 「性格」也只在这里被经历塑形（persona.shape：情绪基线/关系信任，
      极慢、有界、证据不足不动）；
    - 「遗忘」不删任何行——情节流只追加 [DESIGN 规则 2]，遗忘发生在检索侧
      （时间核权重），这是设计不是偷懒。

心智游移做什么：
    空闲时随机抽几段情节做联想（ρ=0.55 / K=200 / 抽样，[GRAPH §9.5]），
    产出不一定说出来，但会写回记忆（rel=3，L3 联想——只能说「让我想起…」，
    不能当事实陈述 [DESIGN §6 第一层]）。
"""
from .. import config
from ..limbic import rhythm
from ..limbic.persona import Persona


class Offline:
    def __init__(self, digital_human):
        self.dh = digital_human

    # ------------------------------------------------ 巩固
    def consolidate(self, t, min_mentions=3):
        """返回更新的自我叙事条数。性格塑形在收尾时顺带完成（persona.shape）。"""
        store = self.dh.store
        made = 0
        evs = store.con.execute(
            "SELECT event_id,label,key,t_start,t_end FROM event").fetchall()
        for ev in evs:
            n = store.con.execute(
                "SELECT COUNT(*) FROM mention WHERE event_id=?",
                (ev["event_id"],)).fetchone()[0]
            if n < min_mentions:
                continue
            if ev["key"] and ev["key"].startswith("小星|"):
                row = store.con.execute(
                    "SELECT f.value FROM fact f JOIN mention m ON m.obs_id=f.src_obs "
                    "WHERE m.event_id=? AND f.status NOT IN ('retracted','rejected') LIMIT 1",
                    (ev["event_id"],)).fetchone()
                if row is None:
                    continue
                pred = ev["key"].split("|")[1]
                claim = "我的%s是%s（%d 种说法互相印证）" % (pred, row["value"], n)
                if not any(claim[:12] == r[1][:12] for r in store.self_narrs()):
                    store.add_self_narr(claim, 0.6 + 0.1 * n, t)
                    made += 1
        # 性格塑形：经历极性 -> 情绪基线/关系信任（极慢、有界、证据不足不动）
        try:
            Persona(self.dh).shape(t)
        except Exception as exc:                # noqa: BLE001
            # 「塑形失败不影响巩固本身」是有意为之，但失败必须可观测——
            # 静默吞掉的失败等于没发生，而且没人知道要修（审查 P3-4）
            print("[growth] 塑形失败（不影响巩固）：%s" % exc, flush=True)
        return made

    def _wander_seed_facts(self, k=3):
        """游移的兜底种子：优先编码强度高的经历。

        人放空时更爱回味情绪重的事——种子按 obs.salience（写入时右脑 gate
        落的）降序取，中性行（EMO_SAL_BASE）退回按时间。"""
        return [int(r[0]) for r in self.dh.store.con.execute(
            "SELECT f.fact_id FROM fact f JOIN obs o ON o.obs_id=f.src_obs "
            "WHERE f.status NOT IN ('retracted','rejected') "
            "ORDER BY COALESCE(o.salience, ?) DESC, f.written_t DESC LIMIT ?",
            (config.EMO_SAL_BASE, k))]

    # ------------------------------------------------ 心智游移
    def wander(self, t, rng, rounds=None, per_round=None, say_seed=None):
        """空闲触发。种子 = 最近进工作记忆的事 + 当前心情。

        昼夜软调制：深夜（WANDER_NIGHT_RANGE 跨夜窗）游移更深更长——
        没人说话的夜里更爱翻旧事；白天保持轻量。不锁时段（deep 是参数
        不是闸门，深夜白天都会游移）。
        返回 dict(thoughts=[联想出的话], deep=是否夜间深游移)。
        写回 obs(kind='infer', rel=3)。初生期不游移（孩子先学会记眼前，
        长大才会走神——成长层的阶段门）。
        """
        g = getattr(self.dh, "growth", None)
        if g is not None and not g.stage_info().get("wander", True):
            return dict(thoughts=[], touched=0, repeat_rate=0.0, seen={},
                        deep=False)
        deep = (config.WANDER_NIGHT_DEEP_ON
                and rhythm.in_window(rhythm.hour_of(t),
                                     *config.WANDER_NIGHT_RANGE))
        if deep and rounds is None and per_round is None:
            rounds, per_round = (config.WANDER_NIGHT_ROUNDS,
                                 config.WANDER_NIGHT_PER_ROUND)
        else:
            rounds = config.ASSOC_ROUNDS if rounds is None else rounds
            per_round = min(config.ASSOC_PER_ROUND
                            if per_round is None else per_round,
                            6)     # 游移是轻量的，不像主动回忆开满 20 条
        dh = self.dh
        seeds = {}
        for it in dh.wm.items[-3:]:
            fid = it.get("fact_id") if isinstance(it, dict) else None
            if fid is not None:
                seeds[fid] = 1.0
        if not seeds:
            seeds = {fid: 1.0 for fid in self._wander_seed_facts()}
        if not seeds:
            return dict(thoughts=[], deep=deep)
        res = dh.graph.associate(seeds, rng, rounds=rounds, per_round=per_round)
        thoughts = []
        for picks in res["picks"]:
            for fid in picks[:1]:
                row = dh.store.fact_row(fid)
                if row is None:
                    continue
                obs = dh.store.obs_row(row["src_obs"])
                text = obs["payload"] if obs is not None else ""
                # 小记忆库里联想会打转（节点太少），游移的话别重复
                if text and text not in thoughts:
                    thoughts.append(text)
        if thoughts:
            # 写回：L3 联想，kind=infer；只能以「让我想起」的口吻说，不当事实
            dh.store.add_obs(t, "infer", "mind", "｜".join(thoughts[:2]),
                             source="mind", rel=3, seg_bnd=0.0)
            if deep:
                self._deep_wander_narr(t)
        return dict(thoughts=thoughts, touched=res["touched"],
                    repeat_rate=res["repeat_rate"], seen=res.get("seen", {}),
                    deep=deep)

    def _deep_wander_narr(self, t):
        """深夜深游移的沉淀：每满 WANDER_DEEP_NARR_EVERY 次，往自我叙事记
        一条「我爱深夜翻旧事」。只记自我认知 flavored 的话——联想内容本身
        走 obs(infer) 落底，不塞进自我认知段（提示词 top-3 位宝贵）。"""
        n = int(self.dh.store.get_meta("wander_deep_n") or 0) + 1
        self.dh.store.set_meta("wander_deep_n", n)
        claim = "深夜安静时我会自己翻旧事想"
        if n % config.WANDER_DEEP_NARR_EVERY == 0 and not any(
                claim[:12] == r[1][:12] for r in self.dh.store.self_narrs()):
            self.dh.store.add_self_narr(claim, 0.55, t)
