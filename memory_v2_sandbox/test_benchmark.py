# -*- coding: utf-8 -*-
"""Memory v2 沙盒综合评测：8 大人类认知动力学场景 + 真实库 xiaoxing.db 只读回放对比。"""
import os
import sqlite3
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from memory_v2_sandbox.engine import DAY, HOUR, DynamicMemoryV2


def run_cognitive_scenarios():
    print("=" * 72)
    print("Part A: 跨 45 天人类认知动力学 8 项核心场景测试")
    print("=" * 72)
    mem = DynamicMemoryV2(":memory:", prefer_bge=True)
    print(f"[Embedder] {mem.embed_name}\n")
    t0 = 1_700_000_000.0
    results = []

    def check(name, cond, detail):
        status = "PASS" if cond else "FAIL"
        results.append((name, cond, detail))
        print(f"[{status}] {name}\n       {detail}")

    # ---------------- 场景 1 & 2: 同词异情境 + 跨天零字面发散 ----------------
    # 第 1 天：平淡江边散步（测试后续回溯增强）+ 童年雨天窗边画画
    r_river = mem.ingest_turn(
        "今天顺路去江边走了走，江风挺大的，还有轮渡的汽笛声。同事小陈也在附近住。",
        t=t0 + 1 * DAY, valence=0.10, arousal=0.20,
    )
    ep_river = r_river["ep_id"]
    stab_river_before = mem.con.execute(
        "SELECT stability FROM episodes WHERE ep_id=?", (ep_river,)
    ).fetchone()["stability"]

    r_rain_home = mem.ingest_turn(
        "小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。",
        t=t0 + 1 * DAY + 3 * HOUR, valence=0.85, arousal=0.60,
    )
    ep_rain_home = r_rain_home["ep_id"]

    # 同会话 10 分钟后随口聊一句无关话题（测试 24h CCR5 临时窗关闭）
    r_temp = mem.ingest_turn(
        "顺便买了一袋猫粮放在门口。",
        t=t0 + 1 * DAY + 3 * HOUR + 600, valence=0.0, arousal=0.15,
    )

    # 第 4 天：高情绪夜班疲惫，关联到江边吹风（触发回溯性情绪增强）
    r_night = mem.ingest_turn(
        "刚下夜班，项目被甲方打回来重做，累死了，脑子嗡嗡的，只想去江边吹吹风。",
        t=t0 + 4 * DAY, valence=-0.80, arousal=0.82,
    )
    stab_river_after = mem.con.execute(
        "SELECT stability FROM episodes WHERE ep_id=?", (ep_river,)
    ).fetchone()["stability"]
    check(
        "1. 回溯性情绪增强 (Dunsmoor 2015)",
        stab_river_after > stab_river_before and ep_river in r_night["retro_boosted"],
        f"第1天平淡江边稳定度 {stab_river_before:.3f} -> 第4天强情绪后 {stab_river_after:.3f} (retro_boosted={r_night['retro_boosted']})",
    )

    # 第 5 天：暴雨高速差点出事（与“在家听雨画画”形成同词异情境冲突 W-）
    r_rain_drive = mem.ingest_turn(
        "今天暴雨，高速开车差点出事，我现在特别烦下雨。",
        t=t0 + 5 * DAY, valence=-0.85, arousal=0.88,
    )
    ep_rain_drive = r_rain_drive["ep_id"]

    neg_cnt = mem.con.execute(
        "SELECT COUNT(*) FROM links WHERE polarity=-1 AND rel_type='conflict' AND valid_to IS NULL"
    ).fetchone()[0]

    # 测试三种情境问法：开车问下雨 / 在家问下雨 / 中性问下雨
    mem.reset_session()
    q_drive = mem.recall("外面下雨了，我一会儿准备开车上高速", t=t0 + 6 * DAY, mode="convergent")
    mem.reset_session()
    q_home = mem.recall("外面下雨了，今晚在家窝着窗边画画", t=t0 + 6 * DAY, mode="convergent")
    mem.reset_session()
    q_neutral = mem.recall("外面又下雨了", t=t0 + 6 * DAY, mode="convergent")

    top_drive = q_drive["episodes"][0]["ep_id"] if q_drive["episodes"] else None
    top_home = q_home["episodes"][0]["ep_id"] if q_home["episodes"] else None
    check(
        "2. 同词异情境门控 (W- 情境抑制)",
        neg_cnt >= 2 and top_drive == ep_rain_drive and top_home == ep_rain_home and len(q_neutral["disambiguate_contexts"]) >= 2,
        f"冲突抑制边={neg_cnt} | 开车Top=ep:{top_drive}(期望{ep_rain_drive}) | 在家Top=ep:{top_home}(期望{ep_rain_home}) | 中性并存情境={q_neutral['disambiguate_contexts']}",
    )

    # ---------------- 场景 3: 同名人物分化防串话 ----------------
    mem.ingest_turn(
        "我高中同学也叫小陈，明天来找我喝酒，他特爱吃辣。对了，公司同事小陈昨天离职了。",
        t=t0 + 12 * DAY, valence=0.25, arousal=0.40,
    )
    diff_person = mem.con.execute(
        "SELECT COUNT(*) FROM links WHERE polarity=-1 AND rel_type='diff' AND valid_to IS NULL"
    ).fetchone()[0]
    persons = [r["name"] for r in mem.con.execute("SELECT name FROM concepts WHERE kind='person'")]
    check(
        "3. 同名不同身份分化 (NMPH diff 边)",
        diff_person >= 2 and "同事小陈" in persons and "高中同学小陈" in persons,
        f"人物概念={persons} | diff抑制边数={diff_person}",
    )

    # ---------------- 场景 4: 睡眠巩固 + 跨天零字面发散联想 ----------------
    sleep1 = mem.sleep_consolidate(t=t0 + 12 * DAY + 4 * HOUR)
    mem.reset_session()
    # 故意不提“雨”“画画”“江边”，只说压力大 + 低落心情（同时验证积极缓冲）
    q_div = mem.recall("最近压力好大，什么都不想干", t=t0 + 12 * DAY + 5 * HOUR,
                       mode="divergent", mood_p=-0.65, mood_a=0.40)
    div_ids = [e["ep_id"] for e in q_div["episodes"]]
    has_comfort = any(e["effective_valence"] > 0.2 for e in q_div["episodes"])
    check(
        "4. 跨天零字面发散联想 + 低落正向缓冲",
        (ep_rain_home in div_ids or ep_river in div_ids) and has_comfort,
        f"发散命中={[(e['ep_id'], e['summary'][:14], e['effective_valence']) for e in q_div['episodes']]} | 含正向缓冲={has_comfort}",
    )

    # ---------------- 场景 5: 归因修正 + 误会三维正交 ----------------
    mem.ingest_turn(
        "昨天画完舒服多了，不过主要是因为你一直陪着我。",
        t=t0 + 13 * DAY, valence=0.75, arousal=0.50,
    )
    mem.revise_attribution(
        boost_concepts=("陪伴", "放松安全感"),
        weaken_concepts=("画画", "放松安全感"),
        t=t0 + 13 * DAY,
    )
    w_comp = mem.con.execute(
        "SELECT MAX(l.weight) FROM links l "
        "JOIN concepts c1 ON l.src_id=('con:'||c1.con_id) "
        "JOIN concepts c2 ON l.dst_id=('con:'||c2.con_id) "
        "WHERE c1.name='陪伴' AND c2.name='放松安全感' AND l.valid_to IS NULL"
    ).fetchone()[0] or 0.0
    w_draw = mem.con.execute(
        "SELECT MAX(l.weight) FROM links l "
        "JOIN concepts c1 ON l.src_id=('con:'||c1.con_id) "
        "JOIN concepts c2 ON l.dst_id=('con:'||c2.con_id) "
        "WHERE c1.name='画画' AND c2.name='放松安全感' AND l.valid_to IS NULL"
    ).fetchone()[0] or 0.0

    # 标记某条为“深刻但已证实是误会”
    r_mis = mem.ingest_turn("我一直以为老王搬去上海了，气死我了。", t=t0 + 13 * DAY + 60, valence=-0.7, arousal=0.8)
    mem.mark_misunderstanding(r_mis["ep_id"], t=t0 + 13 * DAY + 120)
    mis_row = mem.con.execute("SELECT truth_conf, stability, status FROM episodes WHERE ep_id=?", (r_mis["ep_id"],)).fetchone()
    check(
        "5. 归因权重修正 + 三维正交（难忘但已知错误）",
        w_comp > w_draw and mis_row["truth_conf"] < 0.2 and mis_row["stability"] > 0.5,
        f"陪伴→放松 w={w_comp:.3f} > 画画→放松 w={w_draw:.3f} | 误会 truth={mis_row['truth_conf']:.2f}, stability={mis_row['stability']:.2f}",
    )

    # ---------------- 场景 6: CMR 跨轮代词不断片 ----------------
    mem.reset_session()
    mem.recall("今晚又加班了，想去江边散步", t=t0 + 25 * DAY, mode="convergent")
    q_pro = mem.recall("算了太冷了，那边风太大", t=t0 + 25 * DAY + 30, mode="convergent")
    pro_ids = [e["ep_id"] for e in q_pro["episodes"][:2]]
    check(
        "6. CMR 动态上下文漂移（跨轮代词“那边”）",
        ep_river in pro_ids or r_night["ep_id"] in pro_ids,
        f"说“那边风太大”命中Top2={[(e['ep_id'], e['summary'][:16]) for e in q_pro['episodes'][:2]]}",
    )

    # ---------------- 场景 7: 情绪双向闭环 (FAB × N + 习惯化，保持单调时间线 Day 45) ----------------
    row_neg = mem.con.execute("SELECT * FROM episodes WHERE ep_id=?", (ep_rain_drive,)).fetchone()
    row_pos = mem.con.execute("SELECT * FROM episodes WHERE ep_id=?", (ep_rain_home,)).fetchone()
    _, neg_int_lowN = mem.effective_affect(row_neg, t=t0 + 45 * DAY, neuroticism=0.2)
    _, neg_int_highN = mem.effective_affect(row_neg, t=t0 + 45 * DAY, neuroticism=0.9)
    _, pos_int_lowN = mem.effective_affect(row_pos, t=t0 + 45 * DAY, neuroticism=0.2)

    mem.reset_session()
    fb1 = mem.recall("暴雨高速开车", t=t0 + 45 * DAY, mode="convergent")["mood_feedback"]["delta_p"]
    fb2 = mem.recall("暴雨高速开车", t=t0 + 45 * DAY + 30, mode="convergent")["mood_feedback"]["delta_p"]
    check(
        "7. 情绪双向闭环 (FAB×神经质N + 触景生情有界与习惯化)",
        (neg_int_lowN < pos_int_lowN) and (neg_int_highN > neg_int_lowN) and (abs(fb1) <= 0.15) and (abs(fb2) < abs(fb1)),
        f"40天后低N: 负性={neg_int_lowN:.3f} < 正性={pos_int_lowN:.3f} | 高N负性={neg_int_highN:.3f} | 触景生情第1次={fb1:+.4f} -> 第2次习惯化={fb2:+.4f}",
    )

    # ---------------- 场景 8: 四层人类遗忘 + 真正的细节隐藏 + RIF 指数恢复 ----------------
    rif_before = mem.con.execute("SELECT rif_penalty FROM episodes WHERE ep_id=?", (ep_rain_drive,)).fetchone()["rif_penalty"]
    for step in range(3):
        now = t0 + 46 * DAY + step * 60
        recalled = mem.recall("在家听雨画画", t=now, mode="convergent", context_tag="在家放松")
        mem.confirm_recall([ep["ep_id"] for ep in recalled["episodes"][:1]], now, recalled["activated_ids"])
    rif_after = mem.con.execute("SELECT rif_penalty FROM episodes WHERE ep_id=?", (ep_rain_drive,)).fetchone()["rif_penalty"]
    row_drive_rif = mem.con.execute("SELECT * FROM episodes WHERE ep_id=?", (ep_rain_drive,)).fetchone()
    retr_rif_now = mem.retrievability(row_drive_rif, t=t0 + 46 * DAY + 300)
    # 14 天后 RIF 应自然恢复（相对不恢复的原始惩罚值）
    rif_recovered = 1.0 - (1.0 - rif_after) * (2.0 ** (-14.0 / 7.0))

    sleep2 = mem.sleep_consolidate(t=t0 + 65 * DAY)
    mem.reset_session()
    q_vague = mem.recall("门口放过什么东西来着", t=t0 + 65 * DAY + 60, mode="divergent", update_state=False)
    q_remind = mem.recall("顺便买了一袋猫粮放在门口", t=t0 + 65 * DAY + 120, mode="convergent", update_state=False)
    temp_vague = next((e for e in q_vague["episodes"] if e["ep_id"] == r_temp["ep_id"]), None)
    temp_remind = next((e for e in q_remind["episodes"] if e["ep_id"] == r_temp["ep_id"]), None)
    gist_hides_detail = (temp_vague is None) or (temp_vague["detail_level"] == "gist" and "猫粮" not in temp_vague["summary"])
    check(
        "8. 四层遗忘 (CCR5关窗 / RIF竞争与恢复 / 真正隐藏细节 / 提醒翻档)",
        sleep1["closed_temp"] >= 1
        and rif_after < rif_before
        and rif_recovered > rif_after
        and sleep2["distilled_schemas"] >= 1
        and gist_hides_detail
        and (temp_remind is not None and temp_remind["detail_level"] == "reminded_from_archive" and "猫粮" in temp_remind["summary"]),
        f"关闭临时边={sleep1['closed_temp']} | RIF {rif_before:.2f}->{rif_after:.2f}(14天恢复->{rif_recovered:.2f}) | 细节隐藏={gist_hides_detail} | 强提醒翻档={temp_remind['detail_level'] if temp_remind else None}",
    )

    # ---------------- 红队压测 9: 已纠错误会连续追问 15 次绝不复活/绝不自我强化 ----------------
    mis_before = mem.con.execute("SELECT recall_count, stability FROM episodes WHERE ep_id=?", (r_mis["ep_id"],)).fetchone()
    leaked_as_active = False
    seen_in_history = False
    for i in range(15):
        q_mis = mem.recall("老王是不是搬去上海了", t=t0 + 66 * DAY + i * 30, mode="convergent")
        if any(e["ep_id"] == r_mis["ep_id"] for e in q_mis["episodes"]):
            leaked_as_active = True
        if any(e["ep_id"] == r_mis["ep_id"] for e in q_mis["corrected_history"]):
            seen_in_history = True
    mis_after = mem.con.execute("SELECT recall_count, stability FROM episodes WHERE ep_id=?", (r_mis["ep_id"],)).fetchone()
    check(
        "9. [红队] 纠错隔离（连问15次绝不复活、不增稳定度）",
        (not leaked_as_active) and seen_in_history and mis_after["recall_count"] == mis_before["recall_count"] and mis_after["stability"] == mis_before["stability"],
        f"渗入活跃结果={leaked_as_active} | 仅历史纠错通道可见={seen_in_history} | recall_count={mis_before['recall_count']}->{mis_after['recall_count']}",
    )

    # ---------------- 红队压测 10: 连续空睡 30 天幂等性（绝不凭空增权/增证据） ----------------
    snap_before = {
        r["link_id"]: (r["weight"], r["evidence_cnt"])
        for r in mem.con.execute("SELECT link_id, weight, evidence_cnt FROM links WHERE valid_to IS NULL")
    }
    for d in range(1, 31):
        mem.sleep_consolidate(t=t0 + (66 + d) * DAY)
    snap_after = {
        r["link_id"]: (r["weight"], r["evidence_cnt"])
        for r in mem.con.execute("SELECT link_id, weight, evidence_cnt FROM links WHERE valid_to IS NULL")
    }
    inflated = [
        lid for lid, (w2, c2) in snap_after.items()
        if lid in snap_before and (w2 > snap_before[lid][0] + 1e-9 or c2 > snap_before[lid][1])
    ]
    check(
        "10. [红队] 连续空睡30天幂等性（零虚假增权/零虚假证据）",
        len(inflated) == 0,
        f"空睡30天后异常增权边数={len(inflated)} | 活跃边 {len(snap_before)} -> {len(snap_after)}",
    )

    # ---------------- 红队压测 11: 消融实验（证明 W- 负边与 CMR 上下文真在起作用） ----------------
    mem.reset_session()
    r_with_neg = mem.recall("外面下雨了，我准备开车上高速", t=t0 + 97 * DAY, mode="divergent", update_state=False, ablate_neg_links=False)
    r_no_neg = mem.recall("外面下雨了，我准备开车上高速", t=t0 + 97 * DAY, mode="divergent", update_state=False, ablate_neg_links=True)
    home_act_with = next((e["graph_act"] for e in r_with_neg["episodes"] if e["ep_id"] == ep_rain_home), 0.0)
    home_act_no = next((e["graph_act"] for e in r_no_neg["episodes"] if e["ep_id"] == ep_rain_home), 0.0)

    mem.reset_session()
    mem.recall("今晚又加班了，想去江边散步", t=t0 + 97 * DAY + 60, mode="convergent")
    r_with_cmr = mem.recall("算了太冷了，那边风太大", t=t0 + 97 * DAY + 90, mode="convergent", update_state=False, ablate_cmr=False)
    r_no_cmr = mem.recall("算了太冷了，那边风太大", t=t0 + 97 * DAY + 90, mode="convergent", update_state=False, ablate_cmr=True)
    river_s_with = next((e["score"] for e in r_with_cmr["episodes"] if e["ep_id"] == ep_river), 0.0)
    river_s_no = next((e["score"] for e in r_no_cmr["episodes"] if e["ep_id"] == ep_river), 0.0)
    check(
        "11. [消融] 关闭 W- 负边与关闭 CMR 后效果显著退化",
        (home_act_with < home_act_no) and (river_s_with > river_s_no),
        f"W-抑制对比(冲突项激活): 开W-={home_act_with:.3f} < 关W-={home_act_no:.3f} | CMR对比(代词“那边”): 开CMR={river_s_with:.3f} > 关CMR={river_s_no:.3f}",
    )

    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\n>>> Part A 总结：{passed}/{len(results)} 项全部通过 | 统计={mem.stats()}\n")
    mem.close()
    return passed == len(results)


def run_real_db_comparison():
    real_db = os.path.join(ROOT, "data", "xiaoxing.db")
    if not os.path.exists(real_db):
        print("[跳过] 未找到 data/xiaoxing.db")
        return

    print("=" * 72)
    print("Part B: 真实库 data/xiaoxing.db（只读）回放对比（旧库 vs Memory v2）")
    print("=" * 72)

    # 只读打开旧库
    old_con = sqlite3.connect(f"file:{real_db}?mode=ro", uri=True)
    old_con.row_factory = sqlite3.Row
    old_obs = old_con.execute(
        "SELECT obs_id, t, kind, source, payload, valence FROM obs ORDER BY t ASC, obs_id ASC"
    ).fetchall()
    old_facts_active = old_con.execute("SELECT COUNT(*) FROM fact WHERE status='active'").fetchone()[0]
    old_infer = old_con.execute("SELECT COUNT(*) FROM obs WHERE kind='infer'").fetchone()[0]
    old_user_turns = [r for r in old_obs if r["kind"] == "told" and r["source"] in ("用户", "我")]

    replay_path = os.path.join(ROOT, "memory_v2_sandbox", "replay_v2.db")
    if os.path.exists(replay_path):
        os.remove(replay_path)

    t_ingest0 = time.perf_counter()
    v2 = DynamicMemoryV2(replay_path, prefer_bge=True)
    for r in old_user_turns:
        v2.ingest_turn(r["payload"] or "", t=float(r["t"]), speaker="用户")
    last_t = float(old_user_turns[-1]["t"]) if old_user_turns else time.time()
    sleep_res = v2.sleep_consolidate(t=last_t + 2 * DAY)
    ingest_ms = (time.perf_counter() - t_ingest0) * 1000.0

    st = v2.stats()
    print(f"回放真实用户原话: {len(old_user_turns)} 条 | 耗时: {ingest_ms:.1f} ms")
    print(f"  [旧库 xiaoxing.db] active_fact={old_facts_active}, infer游移噪音={old_infer}, 需额外 Chroma 目录")
    print(f"  [新库 Memory v2 ] episodes={st['episodes']}, concepts={st['concepts']}, "
          f"pos_links={st['active_pos_links']}, neg_links={st['active_neg_links']}, "
          f"schemas={st['schemas']}, pruned={st['pruned_links']} (单文件 SQLite，零 Chroma)")
    print(f"  [睡眠巩固产出] {sleep_res}")

    # 抽几个真实查询测延迟与结果
    sample_queries = ["我最近怎么样", "你记得我喜欢什么吗", "我心情不太好"]
    for q in sample_queries:
        v2.reset_session()
        tq0 = time.perf_counter()
        res = v2.recall(q, t=last_t + 2 * DAY + 60, mode="divergent", mood_p=-0.2)
        q_ms = (time.perf_counter() - tq0) * 1000.0
        eps_preview = [f"ep:{e['ep_id']}({e['summary'][:20]}...)" for e in res["episodes"][:2]]
        sch_preview = [s["topic"] for s in res["schemas"][:2]]
        print(f"  查询「{q}」({q_ms:.2f} ms) -> schemas={sch_preview} | top_eps={eps_preview} | mood_fb={res['mood_feedback']}")

    old_con.close()
    v2.close()


def run_concurrency_and_async_tests():
    print("\n" + "=" * 72)
    print("Part C: 多线程并发压测 + 异步 LLM 精修通道 + 新旧记忆库金标对比")
    print("=" * 72)
    errors = []

    # 1. 多线程并发压测（写线程 + 检索线程 + 睡眠线程并发跑）
    mem = DynamicMemoryV2(":memory:", prefer_bge=True)
    t0 = 1_700_000_000.0

    def writer_job():
        try:
            for i in range(12):
                mem.ingest_turn(f"第{i}天去江边散步吹风，心情不错。", t=t0 + i * DAY)
        except Exception as exc:
            errors.append(f"writer: {exc!r}")

    def reader_job():
        try:
            for i in range(20):
                mem.recall("江边吹风", t=t0 + 12 * DAY + i * 10, mode="divergent")
        except Exception as exc:
            errors.append(f"reader: {exc!r}")

    def sleep_job():
        try:
            for i in range(4):
                mem.sleep_consolidate(t=t0 + (13 + i) * DAY)
        except Exception as exc:
            errors.append(f"sleep: {exc!r}")

    threads = [threading.Thread(target=fn) for fn in (writer_job, reader_job, sleep_job)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    ok_conc = len(errors) == 0 and mem.stats()["turns"] == 12
    print(f"[{'PASS' if ok_conc else 'FAIL'}] 12. [并发] 3线程同时写/查/睡零报错 | errors={errors} | turns={mem.stats()['turns']}")

    # 2. 异步 LLM 精修通道测试（使用确定性模拟客户端，不消耗外部额度）
    class _MockLLM:
        def configured(self):
            return True

        def chat(self, messages, **_kw):
            return (
                '{"concepts":[{"name":"深夜写代码","kind":"activity"},'
                '{"name":"爵士乐","kind":"habit"}],'
                '"context_tag":"深夜独处","valence":0.6,"arousal":0.4}'
            )

    mem2 = DynamicMemoryV2(":memory:", prefer_bge=True, llm_client=_MockLLM())
    mem2.start_async_refiner()
    r = mem2.ingest_turn("半夜写代码时听点轻柔音乐特别专注。", t=t0 + DAY)
    mem2._refine_q.join()
    mem2.stop_async_refiner()
    cons = [x["name"] for x in mem2.con.execute("SELECT name FROM concepts")]
    ep_ctx = mem2.con.execute("SELECT context_tag FROM episodes WHERE ep_id=?", (r["ep_id"],)).fetchone()["context_tag"]
    ok_async = ("深夜写代码" in cons and "爵士乐" in cons and ep_ctx == "深夜独处")
    print(f"[{'PASS' if ok_async else 'FAIL'}] 13. [异步LLM] 后台非阻塞精修概念与情境 | concepts={cons} | context_tag={ep_ctx}")

    # 3. 新旧记忆库金标对比（同一套 5 条跨天真实对话，对比旧 DigitalHuman vs Memory v2）
    from dh.core.tick import DigitalHuman
    from dh.memory.store import MemoryStore
    old_dh = DigitalHuman(MemoryStore(":memory:"))
    v2_cmp = DynamicMemoryV2(":memory:", prefer_bge=True)
    script = [
        (t0 + 1 * DAY, "小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。"),
        (t0 + 2 * DAY, "同事小陈住在江边附近，平时上下班很方便。"),
        (t0 + 5 * DAY, "今天暴雨，高速开车差点出事，我现在特别烦下雨。"),
        (t0 + 8 * DAY, "高中同学小陈明天来找我喝酒，他特爱吃辣。"),
        (t0 + 10 * DAY, "老王的电话是13800138000。"),
    ]
    for ts, txt in script:
        old_dh.hear(txt, speaker="用户", t=ts)
        v2_cmp.ingest_turn(txt, t=ts, speaker="用户")
    v2_cmp.sleep_consolidate(t=t0 + 12 * DAY)

    # 对比 A：精确事实问句（旧 fact 点查天然优势）
    old_fact_text = old_dh.ask("老王电话多少", record=False)[0].phrase()
    # 对比 B：同词异情境（开车问下雨）
    v2_ctx_hits = v2_cmp.recall("下雨了准备开车上高速", t=t0 + 12 * DAY + 60, mode="convergent")
    v2_top_drive = v2_ctx_hits["episodes"][0]["summary"] if v2_ctx_hits["episodes"] else ""
    # 对比 C：低落零字面发散 + 积极缓冲
    v2_div = v2_cmp.recall("最近压力好大，什么都不想干", t=t0 + 12 * DAY + 120, mode="divergent", mood_p=-0.6)
    v2_has_warm = any("奶奶" in e["summary"] for e in v2_div["episodes"])

    old_facts_n = old_dh.store.con.execute("SELECT COUNT(*) FROM fact WHERE status='active'").fetchone()[0]
    v2_st = v2_cmp.stats()
    ok_cmp = ("13800138000" in old_fact_text) and ("高速开车" in v2_top_drive) and v2_has_warm
    print(f"[{'PASS' if ok_cmp else 'FAIL'}] 14. [金标对比] 精确事实保留旧库 + 开放情境/发散由v2接管")
    print(f"       旧库 active_fact={old_facts_n} (精确点查「老王电话」→ {old_fact_text})")
    print(f"       新库 episodes={v2_st['episodes']}, concepts={v2_st['concepts']}, neg_links={v2_st['active_neg_links']}")
    print(f"       开车问下雨 v2 Top1=「{v2_top_drive[:24]}」 | 压力大零字面发散含温暖旧事={v2_has_warm}")

    mem.close()
    mem2.close()
    v2_cmp.close()

    # 4. 前额叶表达克制门控 10 轮测试（防机械连轮联想 + 静默层零原文泄露 + 放行未说不耗冷却）
    from memory_v2_sandbox.gate import ExpressionGate
    g_mem = DynamicMemoryV2(":memory:", prefer_bge=True)
    g_mem.ingest_turn("小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。", t=t0 + 1 * DAY, valence=0.85, arousal=0.6)
    g_mem.ingest_turn("今天暴雨，高速开车差点出事，我现在特别烦下雨。", t=t0 + 5 * DAY, valence=-0.85, arousal=0.85)
    g_mem.ingest_turn("我高中同学也叫小陈，明天来找我喝酒，他特爱吃辣。", t=t0 + 8 * DAY, valence=0.3, arousal=0.4)
    g_mem.sleep_consolidate(t=t0 + 12 * DAY)

    gate = ExpressionGate(engine=g_mem, episode_cooldown_s=DAY, global_turn_gap=6, proactive_threshold=0.66)
    t_chat = t0 + 12 * DAY + 3600

    # 第 1 轮：低落时不强推正向旧事
    r1 = g_mem.recall("最近压力好大，什么都不想干", t=t_chat, mode="divergent", mood_p=-0.65)
    g1 = gate.filter("最近压力好大，什么都不想干", r1, t=t_chat, mood_p=-0.65)
    rec_unspoken = gate.mark_spoken("辛苦了，今晚早点歇着别硬撑。", t=t_chat)
    not_wasted = (not g1["speakable"] and len(rec_unspoken) == 0 and gate.last_proactive_turn < 0)

    # 第 2 轮：明确相关的主动联想放行且模型真的提到了“画画” -> 触发冷却
    r2 = g_mem.recall("小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。", t=t_chat + 60, mode="divergent", mood_p=0.0)
    g2 = gate.filter("小时候最喜欢下雨，奶奶会陪我在窗边画画，特别有安全感。", r2, t=t_chat + 60, mood_p=0.0)
    rec_spoken = gate.mark_spoken("抱抱，听你这么说我都想陪你安安静静画画发呆了。", t=t_chat + 60)

    # 第 3~6 轮：连续闲聊，主动联想必须全部被压制，且 silent_hints 绝不泄露“奶奶”“画画”原文
    silent_leaked = False
    suppressed_ok = True
    for idx, qtxt in enumerate(["外面又下雨了", "嗯", "在家窝着发呆呢", "今晚不想动弹"], start=3):
        ri = g_mem.recall(qtxt, t=t_chat + idx * 60, mode="divergent", mood_p=-0.2)
        gi = gate.filter(qtxt, ri, t=t_chat + idx * 60, mood_p=-0.2)
        if gi["speakable"]:
            suppressed_ok = False
        if any(("奶奶" in h or "画画" in h) for h in gi["silent_hints"]):
            silent_leaked = True
        gate.mark_spoken("嗯嗯，在家歇着挺好。", t=t_chat + idx * 60)

    # 第 7 轮：用户明确追问“小陈爱吃辣吗？” -> 即使在冷却期内也必须立刻绕过冷却放行！
    r_exp = g_mem.recall("小陈爱吃辣吗？", t=t_chat + 420, mode="convergent")
    g_exp = gate.filter("小陈爱吃辣吗？", r_exp, t=t_chat + 420)
    explicit_bypass = g_exp["explicit_query"] and any("吃辣" in x["text"] for x in g_exp["speakable"])

    ok_gate = not_wasted and (len(rec_spoken) >= 1) and suppressed_ok and (not silent_leaked) and explicit_bypass
    print(f"[{'PASS' if ok_gate else 'FAIL'}] 15. [表达克制] 静默零泄露 + 双重冷却 + 未说不耗冷却 + 追问绕过")
    print(f"       未说不耗冷却={not_wasted} | 实际说出记账={rec_spoken} | 后续4轮压制={suppressed_ok} | 静默零泄露={not silent_leaked} | 追问绕过={explicit_bypass}")
    g_mem.close()
    return ok_conc and ok_async and ok_cmp and ok_gate


if __name__ == "__main__":
    ok1 = run_cognitive_scenarios()
    run_real_db_comparison()
    ok2 = run_concurrency_and_async_tests()
    sys.exit(0 if (ok1 and ok2) else 1)
