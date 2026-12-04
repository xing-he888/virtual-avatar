# -*- coding: utf-8 -*-
"""识海星云构建器：把「所有对话」变成一张可渲染的星云图。

和 web/chat_service.py:display_graph() 的区别（也是本脚本存在的理由）：
  display_graph  只画 fact 层（现在 7 颗星 / 20 条边），是「记忆的真值投影」
  本脚本          画 obs 全表（现在 391 条经历），
                  连的是**经历之间**的四种真实关系：语义 / 时序 / 轮次 / 实体

产物是一个纯 JSON（meta + clusters + nodes + edges），前端只负责画，
不含任何业务逻辑——识海被定位成「星云展示」，和心智逻辑解耦。

三类节点（实测依据见 识海星云调研_2026-12-01.md §3）：
  kind=dialogue  说了话的经历（told/perceive × text/voice/image）→ 主星，参与布局
  kind=entity    实体枢纽（现在只有 3 个）→ 巨核，参与布局
  kind=dust      元数据经历（appraisal JSON / tune / correct）→ 星尘，
                 文本是 JSON，嵌入无意义，**不参与布局**，按时间贴到相邻主星旁

用法：
    .venv/bin/python tools/nebula_build.py                  # 落到 data/nebula.json
    .venv/bin/python tools/nebula_build.py --out /tmp/x.json --k 8
    .venv/bin/python tools/nebula_build.py --write-vec       # 顺带把缺的向量补进库
    .venv/bin/python tools/nebula_build.py --limit 2000      # 大库只取最近 N 条对话
"""
import argparse
import json
import os
import sqlite3
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DB = os.path.join(ROOT, "data", "xiaoxing.db")

# ---- 图参数（都在实测里定过，见 识海星云调研_2026-12-01.md §4）
K_SEM = 6                  # 语义 kNN 出度；k=6 时 269 主星仍 1 个连通块
SEM_FLOOR = 0.32           # 低于此余弦不连（对话行基线 mean 0.371 / p50 0.413）
# ---- 语义边去 hubness（2026-12-04 实测，269 主星）
# 旧口径（kNN k=6 + floor 0.32）最大度 31、偏度 1.31：少数「万金油」句子被大量
# 无关节点选为近邻（典型：deg 31 的「语音发过去啦，你听听看～」）。
# CSLS 减去各自的 top-k 邻域平均相似度把全局受欢迎的点压下去；
# mutual-kNN ∪ SNN>=3 再滤掉单向的假边。
# 实测 max 度 31→11、偏度 1.31→0.58、边数 1153→727、孤立点 1（由 seq/turn 兜住）。
CSLS_K = 10                # 估 r_x（邻域平均相似度）用的近邻数，比出边 k 稍大更稳
SNN_MIN = 3                # 共享近邻数 >= 此值即保留（不对称但真同义）
W_SEM_CSLS = 0.6           # 边权 = 0.6*norm(csls) + 0.4*(snn/k)
W_SEM_SNN = 0.4
APPRAISE_MAX_GAP = 60.0    # appraisal 锚定到 |dt| <= 60s 内最近的一句台词（实测 100% 命中，dt 中位 0.010s）
FACT_RING = 1.55           # retracted 事实推到星云外环（× SPREAD/2），「曾经以为的事」可见但不参与主图
SEQ_W = 0.9                # 相邻两句的时序边权（扫描：0.9 时时间流比 0.34，语义仍 0.536）
SEQ_DECAY_S = 600.0        # 时序边权按 exp(-dt/SEQ_DECAY_S) 衰减
SEQ_MAX_GAP = 3600.0       # 超过一小时的空隙不连「相邻」
TURN_W = 1.0               # 问-答交替的轮次边（最强的人工结构信号）
TURN_MAX_GAP = 180.0       # 超过 3 分钟不算一轮
ENT_W = 0.55               # 同实体的链式边
ENT_SPAN = 3               # 同实体只连相邻 3 个位置，不建完全图（防团炸）
HUB_CAP = 12               # 实体枢纽最多连 12 颗主星（全连 84 度会变头发团）
DUST_W = 0.12              # 星尘挂到相邻主星的极弱边
ENT_DEG_CAP = 20           # 抄 dh/memory/graph_layer.py:88 的摊薄：实体名下条数越多边越弱
DUP_COS = 0.985            # 近似重复（「你好」×10）单独标出来，前端可折叠
SPREAD = 620.0             # 坐标缩放到直径 ~600（远景星幕从 r=1200 起，不打架）

DIALOGUE = (("told", "perceive"), ("text", "voice", "image"))


def load_obs(con):
    con.row_factory = sqlite3.Row
    return con.execute(
        "SELECT obs_id, t, entity, kind, channel, source, rel, seg_bnd, "
        "valence, payload, salience FROM obs ORDER BY obs_id").fetchall()


def is_dialogue(o):
    return o["kind"] in DIALOGUE[0] and o["channel"] in DIALOGUE[1]


def is_appraisal(o):
    """情绪评估行：kind=infer / channel=appraisal（现在 107 条）。

    旧版当「星尘」挂在主星旁边（DUST_W=0.12 的极弱边），但实测它 100% 可以锚定到
    具体那句台词（距最近 dialogue 行 dt 中位 0.010s、最大 10.74s），
    是「这句话让我有什么情绪」的天然边，不是灰尘。
    """
    return o["kind"] == "infer" and o["channel"] == "appraisal"


def load_facts(con):
    con.row_factory = sqlite3.Row
    return con.execute(
        "SELECT fact_id, entity, predicate, value, valid_from, valid_to, "
        "status, src_obs, conf FROM fact ORDER BY valid_from").fetchall()


def load_events(con):
    con.row_factory = sqlite3.Row
    return con.execute(
        "SELECT event_id, label, key, t_start, t_end FROM event "
        "ORDER BY event_id").fetchall()


def fact_chains(facts):
    """同 (entity, predicate) 下按 valid_from 串成的取代链。

    实测 `你|评价` 三条事实首尾相接零缺口：废物(obs53) → 啥都没做好(obs71) → 错了(obs89)。
    这是记忆系统里最有故事性的结构，旧版在图里完全看不到。
    返回 {old_fact_id: new_fact_id}。
    """
    by = {}
    for f in facts:
        by.setdefault((f["entity"], f["predicate"]), []).append(f)
    nxt = {}
    for _, lst in by.items():
        lst = sorted(lst, key=lambda x: float(x["valid_from"]))
        for a, b in zip(lst, lst[1:]):
            if a["status"] in ("superseded", "retracted"):
                nxt[int(a["fact_id"])] = int(b["fact_id"])
    return nxt


def dup_roots(sub, dpos, idx, val):
    """近似重复归并：同文本或 top-1 余弦 >= DUP_COS 的主星归到最早那颗。

    实测 14 组重复覆盖 54 条 obs（20.1%）——「做个自我介绍」14 次、「你好」10 次。
    旧版只写了 dup 字段没影响边和布局，重复句在图里制造大量假边。
    返回 (dup_root{di: root_di}, dup_set{非根的 di})。
    """
    root = {}
    for di in range(len(dpos)):
        for dj in range(di + 1, len(dpos)):
            gi, gj = dpos[di], dpos[dj]
            same = (sub[gi]["payload"] or "").strip() == (sub[gj]["payload"] or "").strip()
            if same or (int(idx[di, 0]) == dj and float(val[di, 0]) >= DUP_COS):
                root.setdefault(dj, root.get(di, di))
    return root, set(root.keys())


def build_matrix(con, obs, batch=32, write=False):
    """全量 obs 向量：库里有就用，没有的现算（bge，实测 234 条约 2.7s）。

    返回 (M, model, n_filled)。**默认不写库**——补向量是另一个决定：
    写了会改变 retrieve.recall 的召回池（现在故意只索引 told/text）。
    --write-vec 才落库。
    星尘行（JSON payload）也要向量：它们不进布局，但语义边可能用到。
    """
    con.row_factory = sqlite3.Row
    have, model = {}, None
    for r in con.execute("SELECT row_id, dim, v, model FROM vec WHERE kind='obs'"):
        have[r["row_id"]] = np.frombuffer(r["v"], dtype=np.float32, count=r["dim"])
        model = model or r["model"]
    miss = [i for i, o in enumerate(obs) if o["obs_id"] not in have]
    dim = len(next(iter(have.values()))) if have else 512
    M = np.zeros((len(obs), dim), dtype=np.float32)
    for i, o in enumerate(obs):
        v = have.get(o["obs_id"])
        if v is not None:
            M[i] = v
    if miss:
        from dh.memory.embed import bge_embed_batch
        mat = bge_embed_batch([obs[i]["payload"] or " " for i in miss], batch_size=batch)
        if mat is None:
            raise SystemExit("嵌入失败：models/bge-small-zh-v1.5 不可用")
        model = model or "bge-small-zh-v1.5"
        for k, i in enumerate(miss):
            M[i] = mat[k]
        if write:
            for k, i in enumerate(miss):
                con.execute(
                    "INSERT INTO vec(kind,row_id,dim,v,model) VALUES('obs',?,?,?,?) "
                    "ON CONFLICT(kind,row_id) DO UPDATE SET dim=excluded.dim,"
                    "v=excluded.v,model=excluded.model",
                    (obs[i]["obs_id"], dim, M[i].tobytes(), model))
            con.commit()
    n = np.linalg.norm(M, axis=1, keepdims=True)
    n[n == 0] = 1.0
    M /= n
    return M, (model or "unknown"), len(miss)


def knn_blockwise(M, k, block=2048):
    """分块 kNN：不落 N×N 稠密矩阵。

    N=391 时稠密 S 只要 1.2MB，但万级对话是 800MB、十万级 80GB——所以
    从第一版就分块。返回 (idx[N,k], cos[N,k])，只保留 top-k 与真实余弦。
    """
    N = len(M)
    k = min(k, N - 1)
    idx = np.zeros((N, k), dtype=np.int64)
    val = np.zeros((N, k), dtype=np.float64)
    for s in range(0, N, block):
        e = min(s + block, N)
        # macOS Accelerate BLAS 跑完 m@m.T 会留虚假浮点标志（项目既有写法）
        with np.errstate(all="ignore"):
            S = np.nan_to_num(M[s:e] @ M.T).astype(np.float64)
        for r in range(e - s):
            S[r, s + r] = -2.0            # 排除自己
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        pv = np.take_along_axis(S, part, axis=1)
        o = np.argsort(-pv, axis=1)
        idx[s:e] = np.take_along_axis(part, o, axis=1)
        val[s:e] = np.take_along_axis(pv, o, axis=1)
    return idx, val


def sem_edges(Md, didx, dval, dup, k=K_SEM, seq_w=SEQ_W):
    """语义边：CSLS 修正 + (mutual-kNN ∪ SNN>=SNN_MIN)。

    Md/didx/dval 是**只在主星上**算的 kNN（k>=CSLS_K）——旧版在全部 391 行上算 kNN
    再过滤，实测把 appraisal 混进图后余弦基线从 0.461 塌到 0.285。
    dup 是「归并到重复根」的主星下标集合，这些点不出语义边（14 组重复覆盖 54 条 obs，
    20.1%，它们在图里制造大量假边）。
    """
    n = len(Md)
    k = min(k, didx.shape[1])
    kc = min(CSLS_K, didx.shape[1])
    # r_x = top-kc 邻域的平均余弦
    r = dval[:, :kc].mean(axis=1)
    nbr = [set(int(j) for j in didx[i, :k]) for i in range(n)]
    out = {}

    def put(i, j, w):
        if i == j or w <= 0 or i in dup or j in dup:
            return
        a, b = (i, j) if i < j else (j, i)
        if w > out.get((a, b), -1.0):
            out[(a, b)] = float(w)

    raw = {}
    for i in range(n):
        if i in dup:
            continue
        for jj in range(k):
            j = int(didx[i, jj])
            if j in dup:
                continue
            raw[(i, j)] = 2.0 * float(dval[i, jj]) - r[i] - r[j]
    if not raw:
        return [], {}
    lo = min(raw.values())
    hi = max(raw.values())
    span = max(hi - lo, 1e-9)
    for (i, j), c in raw.items():
        mutual = (j, i) in raw
        snn = len(nbr[i] & nbr[j])
        if not mutual and snn < SNN_MIN:
            continue
        w = W_SEM_CSLS * ((c - lo) / span) + W_SEM_SNN * (snn / float(k))
        put(i, j, round(w, 4))
    stat = dict(n=len(out), max_deg=0, skew=0.0, raw_pairs=len(raw))
    if out:
        deg = np.zeros(n, dtype=np.int64)
        for a, b in out:
            deg[a] += 1
            deg[b] += 1
        stat["max_deg"] = int(deg.max())
        stat["skew"] = round(float(abs(deg.mean() - np.median(deg)) / max(deg.std(), 1e-9)), 3)
        stat["isolated"] = int((deg == 0).sum())
    return [(a, b, "sem", w) for (a, b), w in out.items()], stat


def edges_of(obs, dpos, sem, dup, seq_w=SEQ_W):
    """经历级边（只在主星之间）。返回 ([(i, j, kind, w)], ent_pos)。"""
    nd = len(dpos)
    out = {}

    def put(i, j, kind, w):
        if i == j or w <= 0:
            return
        a, b = (i, j) if i < j else (j, i)
        if w > out.get((a, b, kind), -1.0):
            out[(a, b, kind)] = float(w)

    for i, j, kind, w in sem:
        put(i, j, kind, w)
    # seq / turn：时间相邻的两颗主星（重复句不连，否则时间流全是「回到同一句话」的假回路）
    for di in range(nd - 1):
        if di in dup or (di + 1) in dup:
            continue
        a, b = obs[dpos[di]], obs[dpos[di + 1]]
        dt = max(0.0, float(b["t"]) - float(a["t"]))
        if dt < SEQ_MAX_GAP:
            same_seg = (b["seg_bnd"] == 0)
            put(di, di + 1, "seq",
                round(seq_w * float(np.exp(-dt / SEQ_DECAY_S))
                      * (1.0 if same_seg else 0.35), 4))
            # turn：说话人交替且间隔够短 → 一问一答。边权按间隔连续衰减（旧版恒 1.0）
            if a["source"] != b["source"] and dt < TURN_MAX_GAP:
                put(di, di + 1, "turn",
                    round(TURN_W * float(np.exp(-dt / TURN_MAX_GAP)), 4))
    # ent：同实体的时序链（不建完全图），边权按名下条数摊薄（旧版恒 ENT_W）
    pos = {}
    for di, gi in enumerate(dpos):
        if di in dup:
            continue
        for e in set(x for x in (obs[gi]["entity"] or "").split(",") if x):
            pos.setdefault(e, []).append(di)
    for e, idxs in pos.items():
        w = round(ENT_W * min(1.0, ENT_DEG_CAP / float(max(len(idxs), 1))), 4)
        for a in range(len(idxs)):
            for b in range(a + 1, min(a + 1 + ENT_SPAN, len(idxs))):
                put(idxs[a], idxs[b], "ent", w)
    return [(a, b, kind, w) for (a, b, kind), w in out.items()], pos


def _spec_embed(Wm, dim=3):
    """归一化拉普拉斯的前几个非平凡特征向量（社区内部与整体共用的底座）。"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    n = Wm.shape[0]
    if n <= dim + 2:
        return np.random.default_rng(0).normal(0.0, 1.0, (n, dim)), np.zeros(dim)
    d = np.asarray(Wm.sum(axis=1)).ravel()
    d[d == 0] = 1.0
    Dm = sp.diags(1.0 / np.sqrt(d))
    L = sp.eye(n) - Dm @ Wm @ Dm
    kk = min(n - 1, dim + 5)
    ev, evec = eigsh(L, k=kk, which="SM")
    o = np.argsort(ev)
    ev = ev[o]
    evec = evec[:, o]
    return evec[:, 1:1 + dim], ev[1:1 + dim]


def _fit(P, half):
    """按最大绝对值缩放到 [-half, half]，避免特征向量的模长随 N 漂。"""
    m = max(float(np.abs(P).max()), 1e-9)
    return P * (half / m)


def layout(W, dim=3):
    """全局谱嵌入（单团版，保留给 --flat 或社区退化时兜底）。

    实测（269 主星 + 1393 边，diag=0）：
      3D 近邻的语义余弦 0.536 vs 随机 0.370（+0.166），
      相邻对话的 3D 距离只有随机的 0.34 倍——语义与时间流同时保住。
    对比：PCA 语义 0.586 但时间流 0.90（没有流）；力导向 0.478 / 0.89（都差）。
    但全局谱有一个视觉缺陷：社区质心天然共线，整片点云摊成一个细长楔形，
    不像星云。见 layout_nebula。
    """
    P, ev = _spec_embed(W, dim)
    P = _fit(P, SPREAD / 2.0)
    if P[0, 0] < 0:
        P[:, 0] *= -1
    return P, ev


def layout_nebula(W, lab, ncom, t_sec, dim=3,
                  R=300.0, blob=0.8, time_w=0.9):
    """两级布局：先把星团摆成一个球（团间图 + 时间相邻），再团内局部谱嵌入。

    为什么不是全局谱：全局谱的社区质心几乎共线 → 整片是细长楔形。
    为什么不是「球面均分社区」（fib 球）：团被强行等距摆开，拓扑失真。
    这里的团间图 = 社区间真实边权和（保留拓扑） + 时间相邻社区的一条弱边
    （保住「话题随对话推进」的走向）。实测（269 主星 / 11 团）：
      语义 0.605（随机 0.467）+ 时间流 0.538 + 团间最小距 153 + bbox ~900
    对照：全局谱 语义 0.605 / 流 0.445 / bbox 337（楔形）；
          球面均分 语义 0.620 / 流 0.308 / 团距 306（太规矩）。
    """
    import scipy.sparse as sp
    N = W.shape[0]
    lab = np.asarray(lab, dtype=np.int64)
    if ncom <= 1 or N <= ncom + 4:
        return layout(W, dim)
    # ---- 团间图
    Wc = np.zeros((ncom, ncom), dtype=np.float64)
    Wa = W.tocoo()
    for a, b, w in zip(Wa.row, Wa.col, Wa.data):
        ca, cb = lab[a], lab[b]
        if ca != cb:
            Wc[ca, cb] += float(w)
    # ---- 时间走向：按社区平均时间排序，相邻团补一条弱边
    tt = np.asarray(t_sec, dtype=np.float64)
    tc = np.array([tt[lab == c].mean() if (lab == c).any() else 0.0
                   for c in range(ncom)])
    order = np.argsort(tc)
    step = np.median(np.abs(np.diff(tc[order]))) if ncom > 2 else 1.0
    step = max(float(step), 1e-6)
    for a in range(ncom - 1):
        for b in range(a + 1, ncom):
            ca, cb = int(order[a]), int(order[b])
            gap = abs(tc[ca] - tc[cb])
            w = time_w * float(np.exp(-gap / step))
            if w > 0.02:
                Wc[ca, cb] += w
                Wc[cb, ca] += w
    C, _ = _spec_embed(sp.csr_matrix(Wc), dim)
    C = _fit(C, R)
    # ---- 团内局部谱
    P = np.zeros((N, dim), dtype=np.float64)
    for c in range(ncom):
        m = [i for i in range(N) if int(lab[i]) == c]
        if len(m) <= dim + 2:
            rng = np.random.default_rng(c)
            loc = rng.normal(0.0, 1.0, (len(m), dim))
        else:
            loc, _ = _spec_embed(W[np.ix_(m, m)], dim)
            loc = _fit(loc, 1.0)
        rad = blob * (1.0 + 0.5 * np.sqrt(len(m) / 10.0)) * R * 0.62
        P[m] = C[c] + loc * rad
    # ---- 整体归一到 SPREAD
    P = _fit(P, SPREAD / 2.0)
    if P[0, 0] < 0:
        P[:, 0] *= -1
    return P, np.zeros(dim)


def communities(W, obs, dpos, resolution=0.6):
    """Louvain 社区 → 星团。

    实测旧口径（kNN k=6 + floor）269 主星 / 11 社区 / modularity 0.640。
    换成 CSLS+mutual/SNN 后语义边从 1153 掉到 464，图变稀，默认分辨率会把
    269 点切成 54 个碎片团——所以把 resolution 降到 0.6。
    """
    try:
        import networkx as nx
    except ImportError:
        return [0] * W.shape[0], []
    Wc = W.tocoo()
    G = nx.Graph()
    G.add_nodes_from(range(W.shape[0]))
    for a, b, w in zip(Wc.row, Wc.col, Wc.data):
        if a < b:
            G.add_edge(int(a), int(b), weight=float(w))
    comms = nx.community.louvain_communities(G, weight="weight", seed=42,
                                             resolution=resolution)
    comms = sorted(comms, key=len, reverse=True)
    lab = [0] * W.shape[0]
    for ci, c in enumerate(comms):
        for i in c:
            lab[i] = ci
    out = []
    for ci, c in enumerate(comms):
        idxs = sorted(c)
        texts = [obs[dpos[i]]["payload"] or "" for i in idxs]
        out.append(dict(id=ci, n=len(idxs),
                        name=medoid_name(texts),
                        keywords=keywords(texts)))
    return lab, out


def _name_ok(t):
    """能当星团名的原话：排除元数据/标记串，只留人类可读的句子。"""
    s = (t or "").strip()
    if len(s) < 3:
        return False
    if s.startswith("{") or s.startswith("["):        # appraisal JSON
        return False
    if s.startswith("语音条"):                          # 「语音条 4″[2015a22]：…」
        s = s.split("：", 1)[-1] if "：" in s else ""
        return len(s.strip()) >= 3
    if s.startswith("图片:"):
        s = s.split("]", 1)[-1] if "]" in s else ""
        return len(s.strip()) >= 3
    if all(not ("\u4e00" <= ch <= "\u9fff") for ch in s):  # 纯符号/纯英文标签
        return False
    return True


def _name_body(t):
    """取出来当标签的那段本体（语音/图片剥掉前缀标记）。"""
    s = (t or "").strip()
    if s.startswith("语音条") and "：" in s:
        s = s.split("：", 1)[-1].strip()
    elif s.startswith("图片:") and "]" in s:
        s = s.split("]", 1)[-1].strip()
    return s


def medoid_name(texts, limit=14):
    """用「最像这个社区平均值的原话」当名字——比 2-gram 词频可读得多。

    实测对比：2-gram 词频对 JSON 文本会产出 `":·y"·0.` 这种垃圾；
    medoid 产出「语音发出去啦，听见没～」这种能认的句子。
    """
    from collections import Counter
    cand = [_name_body(t) for t in texts if _name_ok(t)]
    cnt = Counter(c for c in cand if c)
    if not cnt:
        return "未命名"
    # 先按出现次数筛掉一次性的噪声，再取最长的一条当代表
    #（短句如「你好」×10 没信息量，长句更像这个话题的样子）
    pool = [t for t, c in cnt.most_common(40)]
    best = max(pool, key=lambda t: (len(t) if len(t) <= 30 else 0))
    return best[:limit] or "未命名"


def keywords(texts, top=4):
    """中文 2-gram 词频（零依赖，不引 jieba），给前端做星团标签的副标题。"""
    from collections import Counter
    stop = set("的了是我你他她它们这那有在和就不都很也说要会吗呢吧啊么什么一个"
               "没有可以还是因为所以但是然后现在已经知道自己觉得那个怎样这么那么"
               "desirability agency novelty goal_relevance other circumstance")
    cnt = Counter()
    for s in texts:
        s = "".join(ch for ch in s if "\u4e00" <= ch <= "\u9fff")
        for i in range(len(s) - 1):
            bg = s[i:i + 2]
            if any(ch in stop for ch in bg):
                continue
            cnt[bg] += 1
    return [w for w, _ in cnt.most_common(top)]


def build_sparse(n, elist):
    """边表 → 对称权重稀疏矩阵（布局/社区共用）。"""
    import scipy.sparse as sp
    if not elist:
        return sp.coo_matrix((n, n)).tocsr()
    a = np.array([e[0] for e in elist])
    b = np.array([e[1] for e in elist])
    w = np.array([e[3] for e in elist], dtype=np.float64)
    rows = np.concatenate([a, b])
    cols = np.concatenate([b, a])
    vals = np.concatenate([w, w])
    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    W.data = np.maximum(W.data, 1e-3)
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=DB)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "nebula.json"))
    ap.add_argument("--k", type=int, default=K_SEM)
    ap.add_argument("--seq-w", type=float, default=SEQ_W,
                    help="时序边权；越大时间流越明显、语义团越松")
    ap.add_argument("--write-vec", action="store_true",
                    help="把补齐的 obs 向量写回 vec 表（会改变检索召回池）")
    ap.add_argument("--limit", type=int, default=0, help="只取最近 N 条对话（大库降采样）")
    ap.add_argument("--flat", action="store_true",
                    help="单团谱布局（会摊成楔形，仅用于对照）")
    ap.add_argument("--galaxy-r", type=float, default=300.0,
                    help="星团质心球半径（相对 SPREAD，最后整体归一）")
    ap.add_argument("--galaxy-blob", type=float, default=0.8,
                    help="团内半径系数，越大团越散")
    ap.add_argument("--time-w", type=float, default=0.9,
                    help="团间时间相邻边的权重（0=纯拓扑）")
    ap.add_argument("--resolution", type=float, default=1.0,
                    help="Louvain 分辨率（实测 0.6→7 团 / 1.0→12 团 / 1.5→15 团）")
    ap.add_argument("--pretty", action="store_true", help="缩进输出（调试用）")
    a = ap.parse_args()

    t0 = time.time()
    con = sqlite3.connect(a.db)
    allobs = load_obs(con)
    dpos = [i for i, o in enumerate(allobs) if is_dialogue(o)]
    if a.limit and len(dpos) > a.limit:
        dpos = dpos[-a.limit:]
    keep = set(dpos)
    dust = [i for i in range(len(allobs)) if i not in keep]
    # 星尘只留与主星时间相邻的（整表都是星尘时全留）
    sel = sorted(keep | set(dust))
    sub = [allobs[i] for i in sel]
    remap = {gi: k for k, gi in enumerate(sel)}
    dpos = [remap[gi] for gi in dpos]
    dust = [remap[gi] for gi in dust]

    M, model, n_fill = build_matrix(con, sub, write=a.write_vec)
    # kNN 只在主星上算：旧版在全部 391 行上算再过滤，实测把 appraisal 混进图后
    # 余弦基线从 0.461 塌到 0.285（appraisal 两两余弦 0.985，几乎同一个向量）。
    Md = M[dpos]
    kk = max(min(max(a.k, CSLS_K), len(dpos) - 1), 1)
    didx, dval = knn_blockwise(Md, kk)
    dup_root, dup_set = dup_roots(sub, dpos, didx, dval)
    sem, sem_stat = sem_edges(Md, didx, dval, dup_set, k=max(a.k, 1),
                              seq_w=a.seq_w)
    elist, ent_pos = edges_of(sub, dpos, sem, dup_set, seq_w=a.seq_w)
    # 重复句不进社区/布局：W 只建在「非重复」主星上，重复句复用根的坐标与星团。
    # 实测排除重复后语义边 1153→464、孤立点 54，重复句若再不出边就在图里彻底散架。
    cpos = [di for di in range(len(dpos)) if di not in dup_set]
    d2c = {di: ci for ci, di in enumerate(cpos)}
    clist = [(d2c[i], d2c[j], kd, w) for i, j, kd, w in elist
             if i in d2c and j in d2c]
    W = build_sparse(len(cpos), clist)
    clab, clusters = communities(W, sub, [dpos[di] for di in cpos],
                                 resolution=a.resolution)
    t_sec = [float(sub[dpos[di]]["t"]) for di in cpos]
    if a.flat or not clusters:
        Pc, evals = layout(W)
    else:
        Pc, evals = layout_nebula(W, clab, len(clusters), t_sec,
                                  R=a.galaxy_r, blob=a.galaxy_blob,
                                  time_w=a.time_w)
    # 展开回全量主星：重复句站到根旁边（很小的偏移），共享星团
    P = np.zeros((len(dpos), 3), dtype=np.float64)
    lab = [0] * len(dpos)
    rng = np.random.default_rng(7)
    for ci, di in enumerate(cpos):
        P[di] = Pc[ci]
        lab[di] = clab[ci]
    for di in sorted(dup_set):
        r = dup_root[di]
        P[di] = P[r] + rng.normal(0.0, 5.0, 3)
        lab[di] = lab[r]

    # ---- 度数：只统计主星图（星尘的度是 1，单独算）
    deg = np.zeros(len(dpos), dtype=np.int64)
    for i, j, _, _ in elist:
        deg[i] += 1
        deg[j] += 1
    for di in dup_set:
        deg[di] = 1

    from dh.extract import Extractor

    def valence_of(o):
        v = o["valence"]
        if v is None and o["payload"]:
            try:
                v = float(Extractor.valence(o["payload"]))
            except Exception:                       # noqa: BLE001
                v = None
        return None if v is None else round(float(v), 3)

    nodes = []
    pos_of = {}                                    # 主星下标 → (x,y,z)
    for di, gi in enumerate(dpos):
        o = sub[gi]
        xyz = (round(float(P[di, 0]), 1), round(float(P[di, 1]), 1),
               round(float(P[di, 2]), 1))
        pos_of[di] = xyz
        nodes.append(dict(
            id="o:%d" % o["obs_id"], oid=o["obs_id"], kind="dialogue",
            label=(o["payload"] or "")[:40], text=o["payload"] or "",
            channel=o["channel"], source=o["source"],
            t=round(float(o["t"]), 3), seg=o["seg_bnd"],
            valence=valence_of(o),
            salience=round(float(o["salience"] or 0.15), 3),
            deg=int(deg[di]), comm=int(lab[di]),
            dup=int(dup_root.get(di, di)),
            x=xyz[0], y=xyz[1], z=xyz[2]))
    # ---- 元数据行：appraisal 锚定到台词（appraise 边），其余保留为 dust
    ts = np.array([float(sub[g]["t"]) for g in dpos], dtype=np.float64)
    n_appraise = 0
    for gi in dust:
        o = sub[gi]
        # 锚点：|dt| <= APPRAISE_MAX_GAP 内时间最近的主星（实测 100% 命中，dt 中位 0.010s）
        j = int(np.searchsorted(ts, float(o["t"])))
        best, bd = None, 1e18
        for cand in (j - 1, j):
            if 0 <= cand < len(dpos):
                d = abs(ts[cand] - float(o["t"]))
                if d < bd:
                    best, bd = cand, d
        if best is None:
            best, bd = 0, 1e18
        base = pos_of[best]
        off = 6.0
        if is_appraisal(o) and bd <= APPRAISE_MAX_GAP:
            kind = "appraisal"
            n_appraise += 1
            anchor = "o:%d" % sub[dpos[best]]["obs_id"]
            off = 9.0
        else:
            kind = "dust"
            anchor = "o:%d" % sub[dpos[best]]["obs_id"]
        nodes.append(dict(
            id="o:%d" % o["obs_id"], oid=o["obs_id"], kind=kind,
            label=(o["payload"] or "")[:40], text=o["payload"] or "",
            channel=o["channel"], source=o["source"],
            t=round(float(o["t"]), 3), seg=o["seg_bnd"],
            valence=valence_of(o),
            salience=round(float(o["salience"] or 0.15), 3),
            deg=1, comm=-1, dup=0, anchor=anchor, dt=round(float(bd), 3),
            x=round(base[0] + (off * (0.3 + np.random.rand())), 1),
            y=round(base[1] + (off * (np.random.rand() - 0.5)), 1),
            z=round(base[2] + (off * (np.random.rand() - 0.5)), 1)))
    # ---- 实体枢纽：放在它名下主星的重心，只连最强的 HUB_CAP 条辐条
    hub_spokes = {}
    for e, dlist in sorted(ent_pos.items()):
        if not dlist:
            continue
        pts = np.array([pos_of[d] for d in dlist])
        cx, cy, cz = pts.mean(axis=0)
        nodes.append(dict(
            id="e:" + e, oid=0, kind="entity", label=e, text="",
            channel="", source="", t=0, seg=0, valence=None,
            salience=1.0, deg=len(dlist), comm=-1, dup=0,
            x=round(float(cx), 1), y=round(float(cy), 1), z=round(float(cz), 1)))
        # 选离枢纽最近的（=语义上最中心的）那些主星做辐条
        dist = np.linalg.norm(pts - np.array([cx, cy, cz]), axis=1)
        hub_spokes[e] = [dlist[i] for i in np.argsort(dist)[:HUB_CAP]]
    edges = [dict(a="o:%d" % sub[dpos[i]]["obs_id"],
                  b="o:%d" % sub[dpos[j]]["obs_id"],
                  kind=kd, w=round(w, 4)) for i, j, kd, w in elist]
    # 枢纽辐条边 + 星尘悬挂边单独追加（不参与布局，不影响坐标）
    for e, spokes in hub_spokes.items():
        for d in spokes:
            edges.append(dict(a="e:" + e, b="o:%d" % sub[dpos[d]]["obs_id"],
                              kind="hub", w=0.8))
    for di in sorted(dup_set):
        edges.append(dict(a="o:%d" % sub[dpos[dup_root[di]]]["obs_id"],
                          b="o:%d" % sub[dpos[di]]["obs_id"],
                          kind="dup", w=0.5))
    for n in nodes:
        if n.get("anchor") and n["kind"] in ("dust", "appraisal"):
            if n["kind"] == "appraisal":
                # 情绪强度当边权：|valence| × salience（旧版恒 DUST_W=0.12）
                v = abs(float(n["valence"] or 0.0))
                w = round(max(0.08, min(1.0, v * float(n["salience"] or 0.15) * 2.0)), 4)
                edges.append(dict(a=n["anchor"], b=n["id"], kind="mood", w=w))
            else:
                edges.append(dict(a=n["anchor"], b=n["id"], kind="dust", w=DUST_W))

    # ---- fact / event 层：实体 → 谓词 → 值 的三段星座 + 取代链
    facts = load_facts(con)
    events = load_events(con)
    chains = fact_chains(facts)
    xyz_of = {n["oid"]: (n["x"], n["y"], n["z"]) for n in nodes
              if n["kind"] in ("dialogue", "dust", "appraisal")}
    ring = SPREAD / 2.0 * FACT_RING
    by_key = {}
    for f in facts:
        by_key.setdefault((f["entity"], f["predicate"]), []).append(f)
    n_fact_nodes = 0
    for key, lst in sorted(by_key.items()):
        # 谓词节点放在这条链所有 src_obs 的重心
        pts = [xyz_of.get(int(f["src_obs"])) for f in lst]
        pts = [p for p in pts if p is not None]
        if not pts:
            continue
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        cz = sum(p[2] for p in pts) / len(pts)
        pid = "p:%s|%s" % key
        nodes.append(dict(
            id=pid, oid=0, kind="predicate", label=key[1], text="",
            channel="", source=key[0], t=0, seg=0, valence=None,
            salience=1.0, deg=len(lst), comm=-1, dup=0,
            x=round(cx, 1), y=round(cy, 1), z=round(cz, 1)))
        ent_id = "e:" + key[0]
        edges.append(dict(a=ent_id, b=pid, kind="core", w=0.7))
        for f in lst:
            src = int(f["src_obs"])
            base = xyz_of.get(src) or (cx, cy, cz)
            if f["status"] == "retracted":
                # 「曾经以为的事」：推到外环，可见但不参与主图
                v = np.array(base, dtype=np.float64)
                nv = np.linalg.norm(v)
                if nv < 1e-6:
                    v = np.array([1.0, 0.0, 0.0])
                    nv = 1.0
                fx, fy, fz = (v / nv * ring).tolist()
            else:
                fx = base[0] * 0.82 + cx * 0.18
                fy = base[1] * 0.82 + cy * 0.18
                fz = base[2] * 0.82 + cz * 0.18
            fid = "f:%d" % int(f["fact_id"])
            nodes.append(dict(
                id=fid, oid=src, kind="fact",
                label="%s = %s" % (key[1], f["value"]),
                text="%s 的 %s 是 %s" % (key[0], key[1], f["value"]),
                channel="", source=key[0],
                t=round(float(f["valid_from"]), 3), seg=0,
                valence=None, salience=round(float(f["conf"] or 0.8), 3),
                deg=2, comm=-1, dup=0,
                status=f["status"], value=f["value"],
                valid_to=(None if f["valid_to"] is None
                          else round(float(f["valid_to"]), 3)),
                x=round(float(fx), 1), y=round(float(fy), 1),
                z=round(float(fz), 1)))
            n_fact_nodes += 1
            wst = {"active": 1.0, "superseded": 0.55, "retracted": 0.25}.get(
                f["status"], 0.5)
            edges.append(dict(a=pid, b=fid, kind="core", w=round(wst, 4)))
            if src in xyz_of:
                edges.append(dict(a="o:%d" % src, b=fid, kind="fact",
                                  w=round(0.9 * wst, 4)))
    # 取代链：旧事实 → 新事实（前端按这条链做从旧到新的流光）
    for old, new in chains.items():
        edges.append(dict(a="f:%d" % old, b="f:%d" % new,
                          kind="wake", w=0.9, chain=True))
    # 事件牌：挂在其 key 对应的谓词上
    for ev in events:
        key = (ev["key"] or "").split("|")
        if len(key) != 2:
            continue
        pid = "p:%s|%s" % (key[0], key[1])
        if not any(n["id"] == pid for n in nodes):
            continue
        pn = next(n for n in nodes if n["id"] == pid)
        nodes.append(dict(
            id="v:%d" % int(ev["event_id"]), oid=0, kind="core",
            label=ev["label"], text=ev["label"],
            channel="", source=key[0],
            t=round(float(ev["t_start"] or 0.0), 3), seg=0,
            valence=None, salience=1.0, deg=1, comm=-1, dup=0,
            x=round(pn["x"] + 14.0, 1), y=round(pn["y"] + 14.0, 1),
            z=round(pn["z"] + 14.0, 1)))
        edges.append(dict(a=pid, b="v:%d" % int(ev["event_id"]),
                          kind="core", w=0.6))

    from collections import Counter
    out = dict(
        meta=dict(built_at=round(time.time(), 3), db=os.path.basename(a.db),
                  # obs_head 是「这次画到哪条经历」的水位线：服务端靠它判断
                  # 库里有没有攒够新经历需要重算（见 web/server.py 的 _nebula_stale）
                  obs_head=int(allobs[-1]["obs_id"]) if allobs else 0,
                  obs_count=len(allobs),
                  model=model, n_nodes=len(nodes), n_edges=len(edges),
                  n_dialogue=len(dpos), n_dust=len(dust),
                  n_entity=sum(1 for n in nodes if n["kind"] == "entity"),
                  n_vector_filled=n_fill, k=a.k, seq_w=a.seq_w,
                  eigenvalues=[round(float(x), 5) for x in evals],
                  schema_version=2,
                  sem_stat=sem_stat,
                  n_fact=len(facts), n_event=len(events),
                  n_appraise=n_appraise, n_dup=len(dup_set),
                  build_seconds=round(time.time() - t0, 2),
                  edge_kinds=sorted({e["kind"] for e in edges})),
        clusters=clusters, nodes=nodes, edges=edges)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        if a.pretty:
            json.dump(out, f, ensure_ascii=False, indent=1)
        else:
            json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    print("nodes %d (主星 %d / 星尘 %d / 枢纽 %d)  edges %d  clusters %d  filled %d"
          % (len(nodes), len(dpos), len(dust), out["meta"]["n_entity"],
             len(edges), len(clusters), n_fill))
    print("edge kinds:", dict(Counter(e["kind"] for e in edges)))
    print("deg p50/p90/p99/max:", np.percentile(deg, [50, 90, 99, 100]).round(1))
    print("eigenvalues:", out["meta"]["eigenvalues"])
    print("%.2fs -> %s (%.0f KB)" % (time.time() - t0, a.out,
                                     os.path.getsize(a.out) / 1024.0))


if __name__ == "__main__":
    main()
