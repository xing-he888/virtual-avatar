#!/usr/bin/env python3
"""Deterministic, stdlib-only analysis of SCALE-QA / TSIM exact-batch CSV outputs.

Reads CSV files strictly from ./exact-batches (relative to the reproduction directory).
Does not modify any files, contact any network, or read parent directories.
Automatically detects complete batches against expected sizes:
    batch_0001: 563, batch_0002: 741, batch_0003: 877, batch_0004: 819
Refuses to mix incomplete batches into paired comparisons.
"""

from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

EXPECTED_COUNTS: Dict[str, int] = {
    "batch_0001": 563,
    "batch_0002": 741,
    "batch_0003": 877,
    "batch_0004": 819,
}

EXPECTED_COLUMNS: Tuple[str, ...] = (
    "id",
    "topic",
    "creator",
    "hit",
    "rank",
    "chars",
    "tokens_est",
    "seconds",
    "returned",
    "num_snippets",
    "all_hit",
)

FILE_RE = re.compile(r"(?:^|[-_])(batch_\d{4})[-_](standard|tsim)\.csv$", re.IGNORECASE)


def quantile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summary_stats(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {
            "n": 0,
            "sum": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "p25": float("nan"),
            "median": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    s = sorted(float(v) for v in vals)
    n = len(s)
    total = sum(s)
    mean = total / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in s) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {
        "n": float(n),
        "sum": total,
        "mean": mean,
        "std": std,
        "min": s[0],
        "p25": quantile(s, 0.25),
        "median": quantile(s, 0.50),
        "p75": quantile(s, 0.75),
        "p90": quantile(s, 0.90),
        "p95": quantile(s, 0.95),
        "p99": quantile(s, 0.99),
        "max": s[-1],
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for discordant counts (b, c).

    Uses log-gamma binomial probabilities to stay numerically safe for any b+c.
    """
    m = b + c
    if m == 0:
        return 1.0
    k_small = min(b, c)
    log_half_m = -m * math.log(2.0)
    log_m_fact = math.lgamma(m + 1.0)
    tail = 0.0
    for i in range(k_small + 1):
        log_p = log_m_fact - math.lgamma(i + 1.0) - math.lgamma(m - i + 1.0) + log_half_m
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def paired_diff_wald_ci(b: int, c: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wald 95% CI for paired binary difference (b - c) / n."""
    if n == 0:
        return (float("nan"), float("nan"))
    diff = (b - c) / n
    var_term = ((b + c) - ((b - c) ** 2) / n) / (n * n)
    se = math.sqrt(max(0.0, var_term))
    return (diff - z * se, diff + z * se)


def fmt_pct(k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    return f"{k}/{n} ({100.0 * k / n:.2f}%)"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_num(x: float, digits: int = 1) -> str:
    if math.isnan(x):
        return "n/a"
    return f"{x:,.{digits}f}"


def fmt_delta_pp(tsim_k: int, std_k: int, n: int) -> str:
    if n == 0:
        return "n/a"
    d = 100.0 * (tsim_k - std_k) / n
    return f"{d:+.2f} pp"


def snippet_bucket(ns: int) -> str:
    if ns == 1:
        return "1"
    if ns == 2:
        return "2"
    if ns == 3:
        return "3"
    if ns >= 4:
        return "4+"
    return str(ns)


def rank_bucket(hit: int, rank: int) -> str:
    if hit == 0:
        return "miss(0)"
    if rank <= 5:
        return str(rank)
    if rank <= 10:
        return "6-10"
    return "11+"


def load_csv(path: Path) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    info: Dict[str, object] = {
        "path": path,
        "name": path.name,
        "columns_ok": False,
        "columns": [],
        "raw_rows": 0,
        "valid_rows": 0,
        "parse_errors": [],
        "duplicate_ids": [],
        "anomalies": Counter(),
    }
    rows: List[Dict[str, object]] = []
    seen_ids: Counter = Counter()

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        info["columns"] = fieldnames
        info["columns_ok"] = tuple(fieldnames) == EXPECTED_COLUMNS
        missing = [c for c in EXPECTED_COLUMNS if c not in fieldnames]
        if missing:
            info["parse_errors"].append(f"Missing columns: {missing}")
            return rows, info

        for line_no, raw in enumerate(reader, start=2):
            info["raw_rows"] = int(info["raw_rows"]) + 1
            try:
                qid = (raw["id"] or "").strip()
                topic = (raw["topic"] or "").strip()
                creator = (raw["creator"] or "").strip()
                hit = int(str(raw["hit"]).strip())
                rank = int(str(raw["rank"]).strip())
                chars = int(str(raw["chars"]).strip())
                tokens_est = int(str(raw["tokens_est"]).strip())
                seconds = float(str(raw["seconds"]).strip())
                returned = int(str(raw["returned"]).strip())
                num_snippets = int(str(raw["num_snippets"]).strip())
                all_hit = int(str(raw["all_hit"]).strip())
            except Exception as exc:
                if len(info["parse_errors"]) < 10:
                    info["parse_errors"].append(f"line {line_no}: {exc}")
                continue

            if not qid:
                if len(info["parse_errors"]) < 10:
                    info["parse_errors"].append(f"line {line_no}: empty id")
                continue

            seen_ids[qid] += 1
            anomalies: Counter = info["anomalies"]  # type: ignore[assignment]
            if hit not in (0, 1):
                anomalies["hit_not_binary"] += 1
            if all_hit not in (0, 1):
                anomalies["all_hit_not_binary"] += 1
            if all_hit == 1 and hit != 1:
                anomalies["all_hit_without_hit"] += 1
            if hit == 1 and rank <= 0:
                anomalies["hit_with_nonpositive_rank"] += 1
            if hit == 0 and rank != 0:
                anomalies["miss_with_nonzero_rank"] += 1
            if hit == 1 and returned > 0 and rank > returned:
                anomalies["rank_gt_returned"] += 1
            if num_snippets == 1 and all_hit != hit:
                anomalies["single_snippet_hit_allhit_mismatch"] += 1
            if num_snippets < 1:
                anomalies["num_snippets_lt_1"] += 1
            if returned <= 0:
                anomalies["returned_le_0"] += 1
            if chars <= 0:
                anomalies["chars_le_0"] += 1
            if tokens_est <= 0:
                anomalies["tokens_est_le_0"] += 1
            if not math.isfinite(seconds) or seconds < 0:
                anomalies["bad_seconds"] += 1

            rows.append(
                {
                    "id": qid,
                    "topic": topic,
                    "creator": creator,
                    "hit": hit,
                    "rank": rank,
                    "chars": chars,
                    "tokens_est": tokens_est,
                    "seconds": seconds,
                    "returned": returned,
                    "num_snippets": num_snippets,
                    "all_hit": all_hit,
                }
            )

    info["valid_rows"] = len(rows)
    info["unique_ids"] = len(seen_ids)
    info["duplicate_ids"] = sorted(k for k, v in seen_ids.items() if v > 1)
    return rows, info


def compute_single_metrics(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hit_k = sum(int(r["hit"]) for r in rows)
    all_hit_k = sum(int(r["all_hit"]) for r in rows)
    partial_k = sum(1 for r in rows if int(r["hit"]) == 1 and int(r["all_hit"]) == 0)
    miss_k = n - hit_k
    multi_rows = [r for r in rows if int(r["num_snippets"]) >= 2]
    multi_hit = sum(int(r["hit"]) for r in multi_rows)
    multi_all = sum(int(r["all_hit"]) for r in multi_rows)
    multi_partial = sum(1 for r in multi_rows if int(r["hit"]) == 1 and int(r["all_hit"]) == 0)
    single_rows = [r for r in rows if int(r["num_snippets"]) == 1]
    single_hit = sum(int(r["hit"]) for r in single_rows)

    hit_ranks = [int(r["rank"]) for r in rows if int(r["hit"]) == 1 and int(r["rank"]) > 0]
    mrr = sum((1.0 / int(r["rank"])) if (int(r["hit"]) == 1 and int(r["rank"]) > 0) else 0.0 for r in rows) / n
    hit_at = {k: sum(1 for r in rows if int(r["hit"]) == 1 and 0 < int(r["rank"]) <= k) for k in (1, 3, 5, 10)}
    rank_dist = Counter(rank_bucket(int(r["hit"]), int(r["rank"])) for r in rows)
    ret_dist = Counter(int(r["returned"]) for r in rows)
    snip_sum = sum(int(r["num_snippets"]) for r in rows)

    chars_s = summary_stats([float(r["chars"]) for r in rows])
    tok_s = summary_stats([float(r["tokens_est"]) for r in rows])
    ret_s = summary_stats([float(r["returned"]) for r in rows])
    sec_s = summary_stats([float(r["seconds"]) for r in rows])
    rank_s = summary_stats([float(x) for x in hit_ranks])

    total_chars = sum(int(r["chars"]) for r in rows)
    total_tok = sum(int(r["tokens_est"]) for r in rows)
    total_ret = sum(int(r["returned"]) for r in rows)
    chars_per_ret = total_chars / total_ret if total_ret else float("nan")
    tok_per_ret = total_tok / total_ret if total_ret else float("nan")
    chars_per_tok = total_chars / total_tok if total_tok else float("nan")

    return {
        "n": n,
        "snip_sum": snip_sum,
        "hit_k": hit_k,
        "all_hit_k": all_hit_k,
        "partial_k": partial_k,
        "miss_k": miss_k,
        "hit_ci": wilson_ci(hit_k, n),
        "all_hit_ci": wilson_ci(all_hit_k, n),
        "single_n": len(single_rows),
        "single_hit": single_hit,
        "multi_n": len(multi_rows),
        "multi_hit": multi_hit,
        "multi_all": multi_all,
        "multi_partial": multi_partial,
        "mrr": mrr,
        "hit_at": hit_at,
        "rank_dist": rank_dist,
        "rank_stats_cond": rank_s,
        "returned_dist": ret_dist,
        "chars": chars_s,
        "tokens_est": tok_s,
        "returned": ret_s,
        "seconds": sec_s,
        "chars_per_ret": chars_per_ret,
        "tok_per_ret": tok_per_ret,
        "chars_per_tok": chars_per_tok,
    }


def compute_paired_binary(pairs: Sequence[Tuple[Dict[str, object], Dict[str, object]]], field: str) -> Dict[str, object]:
    n = len(pairs)
    both_hit = tsim_only = std_only = both_miss = 0
    for s, t in pairs:
        sv = int(s[field])
        tv = int(t[field])
        if sv == 1 and tv == 1:
            both_hit += 1
        elif sv == 0 and tv == 1:
            tsim_only += 1
        elif sv == 1 and tv == 0:
            std_only += 1
        else:
            both_miss += 1
    std_k = both_hit + std_only
    tsim_k = both_hit + tsim_only
    p = mcnemar_exact_p(tsim_only, std_only)
    ci_lo, ci_hi = paired_diff_wald_ci(tsim_only, std_only, n)
    return {
        "n": n,
        "std_k": std_k,
        "tsim_k": tsim_k,
        "both_hit": both_hit,
        "tsim_only": tsim_only,
        "std_only": std_only,
        "both_miss": both_miss,
        "net": tsim_only - std_only,
        "diff_pp": (100.0 * (tsim_k - std_k) / n) if n else float("nan"),
        "ci_pp": (100.0 * ci_lo, 100.0 * ci_hi),
        "p": p,
    }


def print_paired_overview(title: str, pairs: Sequence[Tuple[Dict[str, object], Dict[str, object]]]) -> None:
    std_rows = [s for s, _ in pairs]
    tsim_rows = [t for _, t in pairs]
    sm = compute_single_metrics(std_rows)
    tm = compute_single_metrics(tsim_rows)
    n = len(pairs)
    hit_cmp = compute_paired_binary(pairs, "hit")
    all_cmp = compute_paired_binary(pairs, "all_hit")

    print(f"\n### {title} (n={n}, snippets={sm['snip_sum']})")
    print()
    print("| 指标 | Standard | TSIM | TSIM - Standard | 95% CI (配对差 Wald) | McNemar 精确 p |")
    print("|---|---:|---:|---:|---:|---:|")
    s_lo, s_hi = sm["hit_ci"]  # type: ignore[misc]
    t_lo, t_hi = tm["hit_ci"]  # type: ignore[misc]
    print(
        f"| 任意命中 (hit) | {fmt_pct(hit_cmp['std_k'], n)} [{100*s_lo:.1f}–{100*s_hi:.1f}%] "
        f"| {fmt_pct(hit_cmp['tsim_k'], n)} [{100*t_lo:.1f}–{100*t_hi:.1f}%] "
        f"| {hit_cmp['diff_pp']:+.2f} pp ({hit_cmp['net']:+d}) "
        f"| [{hit_cmp['ci_pp'][0]:+.2f}, {hit_cmp['ci_pp'][1]:+.2f}] pp "
        f"| {fmt_p(hit_cmp['p'])} |"
    )
    sa_lo, sa_hi = sm["all_hit_ci"]  # type: ignore[misc]
    ta_lo, ta_hi = tm["all_hit_ci"]  # type: ignore[misc]
    print(
        f"| 全部命中 (all_hit) | {fmt_pct(all_cmp['std_k'], n)} [{100*sa_lo:.1f}–{100*sa_hi:.1f}%] "
        f"| {fmt_pct(all_cmp['tsim_k'], n)} [{100*ta_lo:.1f}–{100*ta_hi:.1f}%] "
        f"| {all_cmp['diff_pp']:+.2f} pp ({all_cmp['net']:+d}) "
        f"| [{all_cmp['ci_pp'][0]:+.2f}, {all_cmp['ci_pp'][1]:+.2f}] pp "
        f"| {fmt_p(all_cmp['p'])} |"
    )
    print(
        f"| 部分命中 (hit=1, all_hit=0) | {fmt_pct(sm['partial_k'], n)} "
        f"| {fmt_pct(tm['partial_k'], n)} "
        f"| {fmt_delta_pp(tm['partial_k'], sm['partial_k'], n)} ({tm['partial_k'] - sm['partial_k']:+d}) | - | - |"
    )
    if sm["multi_n"] > 0:
        mn = sm["multi_n"]
        mpairs = [(s, t) for s, t in pairs if int(s["num_snippets"]) >= 2]
        m_hit = compute_paired_binary(mpairs, "hit")
        m_all = compute_paired_binary(mpairs, "all_hit")
        print(
            f"| 多证据子集 (ns≥2) 任意命中 | {fmt_pct(sm['multi_hit'], mn)} "
            f"| {fmt_pct(tm['multi_hit'], mn)} "
            f"| {m_hit['diff_pp']:+.2f} pp ({m_hit['net']:+d}) "
            f"| [{m_hit['ci_pp'][0]:+.2f}, {m_hit['ci_pp'][1]:+.2f}] pp | {fmt_p(m_hit['p'])} |"
        )
        print(
            f"| 多证据子集 (ns≥2) 全部命中 | {fmt_pct(sm['multi_all'], mn)} "
            f"| {fmt_pct(tm['multi_all'], mn)} "
            f"| {m_all['diff_pp']:+.2f} pp ({m_all['net']:+d}) "
            f"| [{m_all['ci_pp'][0]:+.2f}, {m_all['ci_pp'][1]:+.2f}] pp | {fmt_p(m_all['p'])} |"
        )
    print(
        f"| MRR (首次命中位次倒数均值) | {sm['mrr']:.4f} | {tm['mrr']:.4f} "
        f"| {tm['mrr'] - sm['mrr']:+.4f} | - | - |"
    )
    for k in (1, 3, 5, 10):
        sk = sm["hit_at"][k]  # type: ignore[index]
        tk = tm["hit_at"][k]  # type: ignore[index]
        if sk == hit_cmp["std_k"] and tk == hit_cmp["tsim_k"] and k > 5:
            continue
        print(
            f"| Hit@{k} | {fmt_pct(sk, n)} | {fmt_pct(tk, n)} "
            f"| {fmt_delta_pp(tk, sk, n)} ({tk - sk:+d}) | - | - |"
        )

    print("\n配对 2×2 列联表：")
    print(
        f"- **任意命中 (hit)**: 双方均中={hit_cmp['both_hit']} | 仅 TSIM 中={hit_cmp['tsim_only']} "
        f"| 仅 Standard 中={hit_cmp['std_only']} | 双方均未中={hit_cmp['both_miss']}"
    )
    print(
        f"- **全部命中 (all_hit)**: 双方均中={all_cmp['both_hit']} | 仅 TSIM 中={all_cmp['tsim_only']} "
        f"| 仅 Standard 中={all_cmp['std_only']} | 双方均未中={all_cmp['both_miss']}"
    )

    both_hit_pairs = [(s, t) for s, t in pairs if int(s["hit"]) == 1 and int(t["hit"]) == 1]
    if both_hit_pairs:
        t_better = sum(1 for s, t in both_hit_pairs if int(t["rank"]) < int(s["rank"]))
        tie = sum(1 for s, t in both_hit_pairs if int(t["rank"]) == int(s["rank"]))
        s_better = sum(1 for s, t in both_hit_pairs if int(t["rank"]) > int(s["rank"]))
        print(
            f"- **双方均任意命中题的首中位次比较 (n={len(both_hit_pairs)})**: "
            f"TSIM 更靠前={t_better} | 相同={tie} | Standard 更靠前={s_better}"
        )

    print("\n首次命中位次分布：")
    buckets = ["1", "2", "3", "4", "5", "6-10", "11+", "miss(0)"]
    print("| 位次 | Standard | TSIM |")
    print("|---|---:|---:|")
    for b in buckets:
        sc = sm["rank_dist"][b]  # type: ignore[index]
        tc = tm["rank_dist"][b]  # type: ignore[index]
        if sc or tc:
            print(f"| {b} | {fmt_pct(sc, n)} | {fmt_pct(tc, n)} |")

    print("\n上下文开销与检索延迟：")
    print("| 开销指标 | Standard (mean / med / p95 / min–max) | TSIM (mean / med / p95 / min–max) | 均值比 (TSIM/Std) | 配对差均值 |")
    print("|---|---:|---:|---:|---:|")
    for key, label, dig in (
        ("chars", "chars", 1),
        ("tokens_est", "tokens_est", 1),
        ("returned", "returned", 2),
        ("seconds", "seconds", 4),
    ):
        ss = sm[key]  # type: ignore[assignment]
        ts = tm[key]  # type: ignore[assignment]
        ratio = ts["mean"] / ss["mean"] if ss["mean"] > 0 else float("nan")
        diff_mean = ts["mean"] - ss["mean"]
        print(
            f"| {label} | {fmt_num(ss['mean'], dig)} / {fmt_num(ss['median'], dig)} / "
            f"{fmt_num(ss['p95'], dig)} / {fmt_num(ss['min'], dig)}–{fmt_num(ss['max'], dig)} "
            f"| {fmt_num(ts['mean'], dig)} / {fmt_num(ts['median'], dig)} / "
            f"{fmt_num(ts['p95'], dig)} / {fmt_num(ts['min'], dig)}–{fmt_num(ts['max'], dig)} "
            f"| {ratio:.3f}x | {diff_mean:+,.{dig}f} |"
        )
    tok_ratios = sorted(float(t["tokens_est"]) / float(s["tokens_est"]) for s, t in pairs if float(s["tokens_est"]) > 0)
    chr_ratios = sorted(float(t["chars"]) / float(s["chars"]) for s, t in pairs if float(s["chars"]) > 0)
    if tok_ratios:
        print(
            f"- 逐题 `tokens_est` 倍率 (TSIM/Std): mean={sum(tok_ratios)/len(tok_ratios):.3f}x, "
            f"median={quantile(tok_ratios, 0.5):.3f}x, IQR=[{quantile(tok_ratios, 0.25):.3f}x, {quantile(tok_ratios, 0.75):.3f}x], "
            f"p95={quantile(tok_ratios, 0.95):.3f}x, min–max={tok_ratios[0]:.3f}x–{tok_ratios[-1]:.3f}x"
        )
    if chr_ratios:
        print(
            f"- 逐题 `chars` 倍率 (TSIM/Std): mean={sum(chr_ratios)/len(chr_ratios):.3f}x, "
            f"median={quantile(chr_ratios, 0.5):.3f}x, IQR=[{quantile(chr_ratios, 0.25):.3f}x, {quantile(chr_ratios, 0.75):.3f}x], "
            f"p95={quantile(chr_ratios, 0.95):.3f}x, min–max={chr_ratios[0]:.3f}x–{chr_ratios[-1]:.3f}x"
        )
    print(
        f"- 块粒度均值: Standard `{sm['chars_per_ret']:.1f}` chars/chunk, `{sm['tok_per_ret']:.1f}` tok/chunk "
        f"(chars/tok={sm['chars_per_tok']:.3f}); "
        f"TSIM `{tm['chars_per_ret']:.1f}` chars/chunk, `{tm['tok_per_ret']:.1f}` tok/chunk "
        f"(chars/tok={tm['chars_per_tok']:.3f})"
    )
    std_ret_top = sm["returned_dist"].most_common(10)  # type: ignore[attr-defined]
    tsim_ret_top = tm["returned_dist"].most_common(10)  # type: ignore[attr-defined]
    print(f"- `returned` 分布 Standard: {dict(sorted(std_ret_top))}")
    print(f"- `returned` 分布 TSIM: {dict(sorted(tsim_ret_top))}")
    std_hit_tok = sm["tokens_est"]["sum"] / hit_cmp["std_k"] if hit_cmp["std_k"] else float("nan")
    tsim_hit_tok = tm["tokens_est"]["sum"] / hit_cmp["tsim_k"] if hit_cmp["tsim_k"] else float("nan")
    std_all_tok = sm["tokens_est"]["sum"] / all_cmp["std_k"] if all_cmp["std_k"] else float("nan")
    tsim_all_tok = tm["tokens_est"]["sum"] / all_cmp["tsim_k"] if all_cmp["tsim_k"] else float("nan")
    print(
        f"- 总 `tokens_est` (累计): Standard={sm['tokens_est']['sum']:,.0f} | TSIM={tm['tokens_est']['sum']:,.0f} "
        f"(差 {tm['tokens_est']['sum'] - sm['tokens_est']['sum']:+,.0f}); "
        f"每命中1题消耗 tok: hit Standard={std_hit_tok:,.1f} vs TSIM={tsim_hit_tok:,.1f}; "
        f"all_hit Standard={std_all_tok:,.1f} vs TSIM={tsim_all_tok:,.1f}"
    )
    print(
        f"- 总检索耗时 `seconds` (累计): Standard={sm['seconds']['sum']:.2f}s (p99={sm['seconds']['p99']:.4f}s) | "
        f"TSIM={tm['seconds']['sum']:.2f}s (p99={tm['seconds']['p99']:.4f}s)"
    )


def print_paired_stratification(
    title: str,
    pairs: Sequence[Tuple[Dict[str, object], Dict[str, object]]],
    key_fn,
    sort_by_key: bool = False,
) -> None:
    groups: Dict[str, List[Tuple[Dict[str, object], Dict[str, object]]]] = defaultdict(list)
    for s, t in pairs:
        groups[str(key_fn(s))].append((s, t))
    if sort_by_key:
        ordered = sorted(groups.items(), key=lambda kv: kv[0])
    else:
        ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    print(f"\n### {title}")
    print()
    print(
        "| 分层 | n | Std hit | TSIM hit | Δhit (T−S) | Std all_hit | TSIM all_hit | Δall (T−S) "
        "| 独中(hit) T/S/双错 | 独中(all) T/S/双错 | Std tok | TSIM tok | tok比 | Std ret | TSIM ret |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, g in ordered:
        n = len(g)
        hc = compute_paired_binary(g, "hit")
        ac = compute_paired_binary(g, "all_hit")
        s_tok = sum(float(s["tokens_est"]) for s, _ in g) / n
        t_tok = sum(float(t["tokens_est"]) for _, t in g) / n
        s_ret = sum(float(s["returned"]) for s, _ in g) / n
        t_ret = sum(float(t["returned"]) for _, t in g) / n
        ratio = t_tok / s_tok if s_tok > 0 else float("nan")
        print(
            f"| {label} | {n} "
            f"| {100*hc['std_k']/n:.1f}% | {100*hc['tsim_k']/n:.1f}% | {hc['diff_pp']:+.1f} pp "
            f"| {100*ac['std_k']/n:.1f}% | {100*ac['tsim_k']/n:.1f}% | {ac['diff_pp']:+.1f} pp "
            f"| {hc['tsim_only']}/{hc['std_only']}/{hc['both_miss']} "
            f"| {ac['tsim_only']}/{ac['std_only']}/{ac['both_miss']} "
            f"| {s_tok:.0f} | {t_tok:.0f} | {ratio:.2f}x "
            f"| {s_ret:.2f} | {t_ret:.2f} |"
        )


def print_overhead_by_outcome(pairs: Sequence[Tuple[Dict[str, object], Dict[str, object]]]) -> None:
    print("\n### 配对上下文开销按命中结果分组（检验长上下文是否解释命中率）")
    for metric, label in (("hit", "任意命中 (hit)"), ("all_hit", "全部命中 (all_hit)")):
        print(f"\n按 **{label}** 分组：")
        print("| 结果 | n | Std chars | TSIM chars | Std tok | TSIM tok | tok比 | Std ret | TSIM ret | Std sec | TSIM sec |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for lbl, cond in (
            ("双方均中", lambda s, t, m=metric: int(s[m]) == 1 and int(t[m]) == 1),
            ("仅 TSIM 中", lambda s, t, m=metric: int(s[m]) == 0 and int(t[m]) == 1),
            ("仅 Standard 中", lambda s, t, m=metric: int(s[m]) == 1 and int(t[m]) == 0),
            ("双方均未中", lambda s, t, m=metric: int(s[m]) == 0 and int(t[m]) == 0),
        ):
            g = [(s, t) for s, t in pairs if cond(s, t)]
            if not g:
                continue
            n = len(g)
            sc = sum(float(s["chars"]) for s, _ in g) / n
            tc = sum(float(t["chars"]) for _, t in g) / n
            st = sum(float(s["tokens_est"]) for s, _ in g) / n
            tt = sum(float(t["tokens_est"]) for _, t in g) / n
            sr = sum(float(s["returned"]) for s, _ in g) / n
            tr = sum(float(t["returned"]) for _, t in g) / n
            ss = sum(float(s["seconds"]) for s, _ in g) / n
            ts = sum(float(t["seconds"]) for _, t in g) / n
            print(
                f"| {lbl} | {n} | {sc:.0f} | {tc:.0f} | {st:.0f} | {tt:.0f} | {tt/st if st else float('nan'):.2f}x "
                f"| {sr:.2f} | {tr:.2f} | {ss:.4f} | {ts:.4f} |"
            )


def fmt_pair_row(batch: str, s: Dict[str, object], t: Dict[str, object]) -> str:
    return (
        f"| {s['id']} | {batch} | {s['topic']} | {s['creator']} | {s['num_snippets']} "
        f"| {s['hit']}/{s['rank']}/{s['all_hit']} | {s['returned']}/{s['tokens_est']}/{s['chars']} "
        f"| {t['hit']}/{t['rank']}/{t['all_hit']} | {t['returned']}/{t['tokens_est']}/{t['chars']} |"
    )


def print_failure_cases(labeled_pairs: Sequence[Tuple[str, Dict[str, object], Dict[str, object]]], limit: int = 12) -> None:
    print("\n### 典型失败与双方独有命中/失败题目 ID（仅含脱敏元数据）")
    categories = [
        (
            "双方均任意未中 (both_miss on hit, 优先高证据数及单证据硬失败)",
            lambda s, t: int(s["hit"]) == 0 and int(t["hit"]) == 0,
            lambda b, s, t: (-int(s["num_snippets"]), str(s["topic"]), str(s["id"])),
        ),
        (
            "双方均任意未中的单证据题 (num_snippets=1, both_miss)",
            lambda s, t: int(s["num_snippets"]) == 1 and int(s["hit"]) == 0 and int(t["hit"]) == 0,
            lambda b, s, t: (str(s["topic"]), -(int(t["tokens_est"]) - int(s["tokens_est"])), str(s["id"])),
        ),
        (
            "仅 Standard 任意命中 / TSIM 完全漏检 (std_only on hit)",
            lambda s, t: int(s["hit"]) == 1 and int(t["hit"]) == 0,
            lambda b, s, t: (int(s["rank"]), -int(s["num_snippets"]), str(s["id"])),
        ),
        (
            "仅 TSIM 任意命中 / Standard 完全漏检 (tsim_only on hit)",
            lambda s, t: int(s["hit"]) == 0 and int(t["hit"]) == 1,
            lambda b, s, t: (int(t["rank"]), -int(s["num_snippets"]), str(s["id"])),
        ),
        (
            "仅 Standard 全部命中但 TSIM 仅部分命中 (std all_hit=1, tsim hit=1 & all_hit=0)",
            lambda s, t: int(s["all_hit"]) == 1 and int(t["hit"]) == 1 and int(t["all_hit"]) == 0,
            lambda b, s, t: (-int(s["num_snippets"]), int(s["rank"]), str(s["id"])),
        ),
        (
            "仅 TSIM 全部命中但 Standard 仅部分命中 (tsim all_hit=1, std hit=1 & all_hit=0)",
            lambda s, t: int(t["all_hit"]) == 1 and int(s["hit"]) == 1 and int(s["all_hit"]) == 0,
            lambda b, s, t: (-int(s["num_snippets"]), int(t["rank"]), str(s["id"])),
        ),
        (
            "TSIM 上下文开销相对 Standard 倍率最高的题目 (极端膨胀)",
            lambda s, t: int(s["tokens_est"]) > 0,
            lambda b, s, t: (-(float(t["tokens_est"]) / float(s["tokens_est"])), -int(t["tokens_est"]), str(s["id"])),
        ),
    ]
    for title, pred, sort_key in categories:
        matched = [(b, s, t) for b, s, t in labeled_pairs if pred(s, t)]
        matched.sort(key=lambda x: sort_key(*x))
        print(f"\n#### {title} (共 {len(matched)} 题，展示前 {min(limit, len(matched))} 题)")
        if not matched:
            print("（无）")
            continue
        print("| id | batch | topic | creator | ns | Std h/r/a | Std ret/tok/chr | TSIM h/r/a | TSIM ret/tok/chr |")
        print("|---|---|---|---|---:|---:|---:|---:|---:|")
        for b, s, t in matched[:limit]:
            print(fmt_pair_row(b, s, t))

    # Also summarize distributions of std_only / tsim_only / both_miss on hit and all_hit
    print("\n#### 独有命中与双错的证据条数构成")
    print("| 集合 | n | ns=1 | ns=2 | ns=3 | ns=4+ | 平均 ns |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, pred in (
        ("hit: 仅 TSIM 中", lambda s, t: int(s["hit"]) == 0 and int(t["hit"]) == 1),
        ("hit: 仅 Standard 中", lambda s, t: int(s["hit"]) == 1 and int(t["hit"]) == 0),
        ("hit: 双方均未中", lambda s, t: int(s["hit"]) == 0 and int(t["hit"]) == 0),
        ("all_hit: 仅 TSIM 中", lambda s, t: int(s["all_hit"]) == 0 and int(t["all_hit"]) == 1),
        ("all_hit: 仅 Standard 中", lambda s, t: int(s["all_hit"]) == 1 and int(t["all_hit"]) == 0),
        ("all_hit: 双方均未中", lambda s, t: int(s["all_hit"]) == 0 and int(t["all_hit"]) == 0),
    ):
        g = [(s, t) for _, s, t in labeled_pairs if pred(s, t)]
        n = len(g)
        if n == 0:
            continue
        bc = Counter(snippet_bucket(int(s["num_snippets"])) for s, _ in g)
        avg_ns = sum(int(s["num_snippets"]) for s, _ in g) / n
        print(
            f"| {name} | {n} | {bc['1']} ({100*bc['1']/n:.1f}%) | {bc['2']} ({100*bc['2']/n:.1f}%) "
            f"| {bc['3']} ({100*bc['3']/n:.1f}%) | {bc['4+']} ({100*bc['4+']/n:.1f}%) | {avg_ns:.2f} |"
        )


def print_single_method_analysis(title: str, batch_rows: Dict[str, List[Dict[str, object]]]) -> None:
    all_rows: List[Dict[str, object]] = []
    for b in sorted(batch_rows):
        all_rows.extend(batch_rows[b])
    if not all_rows:
        print(f"\n## {title}\n无可用完整批次。")
        return

    print(f"\n## {title}")
    overall = compute_single_metrics(all_rows)
    n = int(overall["n"])
    h_lo, h_hi = overall["hit_ci"]  # type: ignore[misc]
    a_lo, a_hi = overall["all_hit_ci"]  # type: ignore[misc]
    print(f"\n完整批次: {sorted(batch_rows.keys())}，合计题数: **{n}**，证据片段总数 `sum(num_snippets)`: **{overall['snip_sum']}**")
    print(
        f"- 任意命中 (`hit`): **{fmt_pct(overall['hit_k'], n)}** [Wilson 95% CI: {100*h_lo:.2f}%–{100*h_hi:.2f}%]\n"
        f"- 全部命中 (`all_hit`): **{fmt_pct(overall['all_hit_k'], n)}** [Wilson 95% CI: {100*a_lo:.2f}%–{100*a_hi:.2f}%]\n"
        f"- 部分命中 (`hit=1, all_hit=0`): **{fmt_pct(overall['partial_k'], n)}**\n"
        f"- 完全未中 (`hit=0`): **{fmt_pct(overall['miss_k'], n)}**\n"
        f"- 单证据 (`ns=1`): {fmt_pct(overall['single_hit'], overall['single_n'])}; "
        f"多证据 (`ns>=2`): hit={fmt_pct(overall['multi_hit'], overall['multi_n'])}, "
        f"all_hit={fmt_pct(overall['multi_all'], overall['multi_n'])}, "
        f"partial={fmt_pct(overall['multi_partial'], overall['multi_n'])}\n"
        f"- MRR: **{overall['mrr']:.4f}**, Hit@1={fmt_pct(overall['hit_at'][1], n)}, "
        f"Hit@3={fmt_pct(overall['hit_at'][3], n)}, Hit@5={fmt_pct(overall['hit_at'][5], n)}\n"
        f"- `chars`: mean={overall['chars']['mean']:,.1f}, med={overall['chars']['median']:,.1f}, "
        f"p95={overall['chars']['p95']:,.1f}, min–max={overall['chars']['min']:,.0f}–{overall['chars']['max']:,.0f}\n"
        f"- `tokens_est`: mean={overall['tokens_est']['mean']:,.1f}, med={overall['tokens_est']['median']:,.1f}, "
        f"p95={overall['tokens_est']['p95']:,.1f}, min–max={overall['tokens_est']['min']:,.0f}–{overall['tokens_est']['max']:,.0f}\n"
        f"- `returned`: mean={overall['returned']['mean']:.2f}, dist={dict(sorted(overall['returned_dist'].items()))}\n"
        f"- 块粒度: {overall['chars_per_ret']:.1f} chars/chunk, {overall['tok_per_ret']:.1f} tok/chunk (chars/tok={overall['chars_per_tok']:.3f})\n"
        f"- `seconds`: mean={overall['seconds']['mean']:.4f}s, med={overall['seconds']['median']:.4f}s, "
        f"p95={overall['seconds']['p95']:.4f}s, p99={overall['seconds']['p99']:.4f}s, "
        f"max={overall['seconds']['max']:.4f}s, total={overall['seconds']['sum']:.2f}s"
    )

    print("\n### 按批次汇总（含批次间难度与题型构成检查）")
    print("| 批次 | 题数 | snippets | 单证据占比 | 平均 ns | hit | all_hit | partial | MRR | chars mean | tok mean | ret mean | sec mean |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for b in sorted(batch_rows):
        rows = batch_rows[b]
        m = compute_single_metrics(rows)
        bn = int(m["n"])
        avg_ns = int(m["snip_sum"]) / bn
        print(
            f"| {b} | {bn} | {m['snip_sum']} | {100*m['single_n']/bn:.1f}% | {avg_ns:.2f} "
            f"| {fmt_pct(m['hit_k'], bn)} | {fmt_pct(m['all_hit_k'], bn)} | {100*m['partial_k']/bn:.1f}% "
            f"| {m['mrr']:.4f} | {m['chars']['mean']:.0f} | {m['tokens_est']['mean']:.0f} "
            f"| {m['returned']['mean']:.2f} | {m['seconds']['mean']:.4f} |"
        )
    if len(batch_rows) > 1:
        print(
            f"| **合计** | **{n}** | **{overall['snip_sum']}** | **{100*overall['single_n']/n:.1f}%** "
            f"| **{overall['snip_sum']/n:.2f}** | **{fmt_pct(overall['hit_k'], n)}** "
            f"| **{fmt_pct(overall['all_hit_k'], n)}** | **{100*overall['partial_k']/n:.1f}%** "
            f"| **{overall['mrr']:.4f}** | **{overall['chars']['mean']:.0f}** "
            f"| **{overall['tokens_est']['mean']:.0f}** | **{overall['returned']['mean']:.2f}** "
            f"| **{overall['seconds']['mean']:.4f}** |"
        )

    for label, key_fn, sort_alpha in (
        ("按精确证据条数 `num_snippets` 分层", lambda r: f"{int(r['num_snippets']):02d}", True),
        ("按证据条数分桶分层", lambda r: snippet_bucket(int(r["num_snippets"])), True),
        ("按领域 `topic` 分层", lambda r: str(r["topic"]), False),
        ("按来源 `creator` 分层", lambda r: str(r["creator"]), False),
    ):
        groups: Dict[str, List[Dict[str, object]]] = defaultdict(list)
        for r in all_rows:
            groups[key_fn(r)].append(r)
        items = sorted(groups.items(), key=(lambda kv: kv[0]) if sort_alpha else (lambda kv: (-len(kv[1]), kv[0])))
        print(f"\n### {label}")
        print("| 分层 | n | 占比 | hit | all_hit | partial | MRR | tok mean | ret mean |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, g in items:
            m = compute_single_metrics(g)
            gn = len(g)
            print(
                f"| {k} | {gn} | {100*gn/n:.1f}% | {fmt_pct(m['hit_k'], gn)} | {fmt_pct(m['all_hit_k'], gn)} "
                f"| {100*m['partial_k']/gn:.1f}% | {m['mrr']:.4f} | {m['tokens_est']['mean']:.0f} | {m['returned']['mean']:.2f} |"
            )

    # Check batch x topic composition drift
    topics = sorted({str(r["topic"]) for r in all_rows})
    if len(batch_rows) > 1 and topics:
        print("\n### 各批次领域占比 (%) 与 all_hit (%) 分布")
        bnames = sorted(batch_rows)
        header = "| topic | " + " | ".join(f"{b} (占比/all_hit)" for b in bnames) + " |"
        sep = "|---|" + "|".join("---:" for _ in bnames) + "|"
        print(header)
        print(sep)
        topic_counts = Counter(str(r["topic"]) for r in all_rows)
        for t, _ in topic_counts.most_common():
            cells = []
            for b in bnames:
                br = batch_rows[b]
                tg = [r for r in br if str(r["topic"]) == t]
                if not tg:
                    cells.append("0 (0.0% / -)")
                else:
                    ah = sum(int(r["all_hit"]) for r in tg)
                    cells.append(f"{len(tg)} ({100*len(tg)/len(br):.1f}% / {100*ah/len(tg):.1f}%)")
            print(f"| {t} | " + " | ".join(cells) + " |")


def main() -> int:
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / "exact-batches"

    print("# TSIM / SCALE-QA 精确批次结果独立分析")
    print(f"- 数据目录: `{data_dir.name}/`")
    print(f"- 预期完整批次题量: {EXPECTED_COUNTS} (合计 {sum(EXPECTED_COUNTS.values())} 题)")

    if not data_dir.exists() or not data_dir.is_dir():
        print(f"ERROR: 目录不存在: {data_dir}")
        return 1

    all_entries = sorted(p for p in data_dir.iterdir() if p.is_file())
    csv_files = [p for p in all_entries if p.suffix.lower() == ".csv"]
    other_files = [p.name for p in all_entries if p.suffix.lower() != ".csv"]

    print(f"- 发现 CSV 文件数: {len(csv_files)}" + (f"（忽略非 CSV 文件: {other_files}）" if other_files else ""))

    complete_data: Dict[str, Dict[str, List[Dict[str, object]]]] = defaultdict(dict)
    inventory_rows: List[Tuple[str, str, str, int, int, str, str, str]] = []
    anomalies_notes: List[str] = []

    for path in csv_files:
        m = FILE_RE.search(path.name)
        rows, info = load_csv(path)
        raw_n = int(info["raw_rows"])
        uniq_n = int(info.get("unique_ids", 0))
        errs: List[str] = info["parse_errors"]  # type: ignore[assignment]
        dups: List[str] = info["duplicate_ids"]  # type: ignore[assignment]
        anoms: Counter = info["anomalies"]  # type: ignore[assignment]

        if not m:
            inventory_rows.append((path.name, "UNKNOWN", "UNKNOWN", raw_n, uniq_n, "-", "UNMATCHED_NAME", "文件名未匹配 batch_XXXX-(standard|tsim).csv"))
            continue

        batch = m.group(1).lower()
        method = m.group(2).lower()
        exp = EXPECTED_COUNTS.get(batch)

        issues: List[str] = []
        if not info["columns_ok"]:
            issues.append(f"columns={info['columns']}")
        if errs:
            issues.append(f"parse_errors={len(errs)}")
        if dups:
            issues.append(f"dup_ids={len(dups)}")
        if anoms:
            issues.append(f"anomalies={dict(anoms)}")
            anomalies_notes.append(f"{path.name}: {dict(anoms)}")

        if exp is None:
            status = "UNKNOWN_BATCH"
        elif not info["columns_ok"] or errs or dups:
            status = "INVALID"
        elif raw_n != exp or uniq_n != exp:
            status = "INCOMPLETE"
        elif method in complete_data[batch]:
            status = "DUPLICATE_FILE"
            issues.append("同一批次+方法存在多个完整CSV，已拒绝自动覆盖")
        else:
            status = "COMPLETE"
            complete_data[batch][method] = rows

        inventory_rows.append(
            (
                path.name,
                batch,
                method,
                raw_n,
                uniq_n,
                str(exp) if exp is not None else "-",
                status,
                "; ".join(issues) if issues else "OK",
            )
        )

    print("\n## 1. 文件清单与完整性审计")
    print("| 文件名 | 批次 | 方法 | 行数 | 唯一ID | 预期 | 状态 | 校验备注 |")
    print("|---|---|---|---:|---:|---:|---|---|")
    for row in inventory_rows:
        print("| " + " | ".join(str(x) for x in row) + " |")

    if anomalies_notes:
        print("\n数据一致性告警：")
        for note in anomalies_notes:
            print(f"- {note}")

    # Check pairing strictly on COMPLETE batches only
    paired_batches: Dict[str, List[Tuple[Dict[str, object], Dict[str, object]]]] = {}
    excluded_batches: List[str] = []

    print("\n### 批次配对检查")
    for batch in sorted(set(EXPECTED_COUNTS.keys()) | set(complete_data.keys())):
        has_s = "standard" in complete_data.get(batch, {})
        has_t = "tsim" in complete_data.get(batch, {})
        if has_s and has_t:
            s_map = {str(r["id"]): r for r in complete_data[batch]["standard"]}
            t_map = {str(r["id"]): r for r in complete_data[batch]["tsim"]}
            if set(s_map.keys()) != set(t_map.keys()):
                only_s = len(set(s_map) - set(t_map))
                only_t = len(set(t_map) - set(s_map))
                print(f"- `{batch}`: **REJECTED** — ID 集合不一致 (only_std={only_s}, only_tsim={only_t})")
                excluded_batches.append(batch)
                continue
            meta_mismatches = 0
            for qid in sorted(s_map):
                sr, tr = s_map[qid], t_map[qid]
                if (sr["topic"], sr["creator"], sr["num_snippets"]) != (tr["topic"], tr["creator"], tr["num_snippets"]):
                    meta_mismatches += 1
            if meta_mismatches:
                print(f"- `{batch}`: **REJECTED** — 元数据不一致 (mismatches={meta_mismatches})")
                excluded_batches.append(batch)
                continue
            ordered_pairs = [(s_map[qid], t_map[qid]) for qid in sorted(s_map)]
            paired_batches[batch] = ordered_pairs
            snip_sum = sum(int(s["num_snippets"]) for s, _ in ordered_pairs)
            print(f"- `{batch}`: **PAIRED_COMPLETE** (n={len(ordered_pairs)}, snippets={snip_sum}, 元数据 100% 一致)")
        elif has_s or has_t:
            present = "standard" if has_s else "tsim"
            missing = "tsim" if has_s else "standard"
            print(f"- `{batch}`: **UNPAIRED** (仅有完整 `{present}`，缺少完整 `{missing}`，已从配对比较中排除)")
            excluded_batches.append(batch)
        else:
            print(f"- `{batch}`: **MISSING_BOTH** (无完整 CSV，已从配对比较中排除)")
            excluded_batches.append(batch)

    # Paired analysis section
    print("\n## 2. 已完成同批配对分析（Standard vs TSIM）")
    if not paired_batches:
        print("当前无任何完整配对批次。")
    else:
        labeled_all_pairs: List[Tuple[str, Dict[str, object], Dict[str, object]]] = []
        all_pairs: List[Tuple[Dict[str, object], Dict[str, object]]] = []
        for b in sorted(paired_batches):
            for s, t in paired_batches[b]:
                labeled_all_pairs.append((b, s, t))
                all_pairs.append((s, t))

        print(f"- 纳入配对批次: **{sorted(paired_batches.keys())}** (共 {len(all_pairs)} 题)")
        print(f"- 已排除/未完成配对批次: {excluded_batches}")

        print_paired_overview(f"全部已完成配对批次合计 ({', '.join(sorted(paired_batches))})", all_pairs)

        if len(paired_batches) > 1:
            print("\n### 各配对批次对比摘要")
            print("| 批次 | n | Std hit | TSIM hit | Δhit | Std all_hit | TSIM all_hit | Δall | McNemar p(all) | Std tok | TSIM tok | tok比 |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for b in sorted(paired_batches):
                g = paired_batches[b]
                gn = len(g)
                hc = compute_paired_binary(g, "hit")
                ac = compute_paired_binary(g, "all_hit")
                st = sum(float(s["tokens_est"]) for s, _ in g) / gn
                tt = sum(float(t["tokens_est"]) for _, t in g) / gn
                print(
                    f"| {b} | {gn} | {fmt_pct(hc['std_k'], gn)} | {fmt_pct(hc['tsim_k'], gn)} | {hc['diff_pp']:+.2f} pp "
                    f"| {fmt_pct(ac['std_k'], gn)} | {fmt_pct(ac['tsim_k'], gn)} | {ac['diff_pp']:+.2f} pp "
                    f"| {fmt_p(ac['p'])} | {st:.0f} | {tt:.0f} | {tt/st if st else float('nan'):.2f}x |"
                )

        print_paired_stratification(
            "按精确证据条数 `num_snippets` 分层配对比较",
            all_pairs,
            lambda r: f"{int(r['num_snippets']):02d}",
            sort_by_key=True,
        )
        print_paired_stratification(
            "按证据条数分桶 (`1`, `2`, `3`, `4+`) 分层配对比较",
            all_pairs,
            lambda r: snippet_bucket(int(r["num_snippets"])),
            sort_by_key=True,
        )
        print_paired_stratification(
            "按领域 `topic` 分层配对比较",
            all_pairs,
            lambda r: str(r["topic"]),
            sort_by_key=False,
        )
        print_paired_stratification(
            "按来源 `creator` 分层配对比较",
            all_pairs,
            lambda r: str(r["creator"]),
            sort_by_key=False,
        )
        print_overhead_by_outcome(all_pairs)
        print_failure_cases(labeled_all_pairs, limit=12)

        # Extra diagnostic: check latency anomalies (first few IDs/max seconds)
        print("\n### 检索延迟异常值与长尾诊断（配对批次）")
        for method, idx in (("Standard", 0), ("TSIM", 1)):
            vals = [(b, str(p[idx]["id"]), float(p[idx]["seconds"]), int(p[idx]["returned"]), int(p[idx]["tokens_est"])) for b, s, t in labeled_all_pairs for p in [(s, t)]]
            vals_sorted = sorted(vals, key=lambda x: -x[2])
            secs = [x[2] for x in vals]
            ss = summary_stats(secs)
            print(
                f"- **{method}**: n={len(secs)}, mean={ss['mean']:.4f}s, med={ss['median']:.4f}s, "
                f"IQR=[{ss['p25']:.4f}s, {ss['p75']:.4f}s], p95={ss['p95']:.4f}s, p99={ss['p99']:.4f}s, max={ss['max']:.4f}s"
            )
            top3 = [(x[0], x[1], round(x[2], 4), x[3], x[4]) for x in vals_sorted[:3]]
            print(f"  - Top-3 最慢 (batch, id, sec, ret, tok): {top3}")

        # Extra diagnostic: per-topic tokens_est / returned ratio for TSIM vs Standard
        print("\n### TSIM 独有失败中 `num_snippets=1` 的位次/开销核查")
        std_only_s1 = [(b, s, t) for b, s, t in labeled_all_pairs if int(s["num_snippets"]) == 1 and int(s["hit"]) == 1 and int(t["hit"]) == 0]
        tsim_only_s1 = [(b, s, t) for b, s, t in labeled_all_pairs if int(s["num_snippets"]) == 1 and int(s["hit"]) == 0 and int(t["hit"]) == 1]
        if std_only_s1:
            print(f"- `ns=1` 仅 Standard 命中 ({len(std_only_s1)} 题): Standard rank 分布={dict(sorted(Counter(int(s['rank']) for _, s, _ in std_only_s1).items()))}")
        if tsim_only_s1:
            print(f"- `ns=1` 仅 TSIM 命中 ({len(tsim_only_s1)} 题): TSIM rank 分布={dict(sorted(Counter(int(t['rank']) for _, _, t in tsim_only_s1).items()))}")

    # Standalone Standard complete batches (3000q if all 4 complete)
    std_complete = {b: complete_data[b]["standard"] for b in sorted(complete_data) if "standard" in complete_data[b]}
    total_std_n = sum(len(v) for v in std_complete.values())
    label_std = f"3. Standard 完整批次全量独立统计（当前 {len(std_complete)}/4 批，共 {total_std_n} 题）"
    print_single_method_analysis(label_std, std_complete)

    # Also summarize TSIM standalone if more than paired batches exist (defensive)
    tsim_complete = {b: complete_data[b]["tsim"] for b in sorted(complete_data) if "tsim" in complete_data[b]}
    if set(tsim_complete.keys()) != set(paired_batches.keys()):
        total_tsim_n = sum(len(v) for v in tsim_complete.values())
        print_single_method_analysis(
            f"4. TSIM 完整批次独立统计（当前 {len(tsim_complete)}/4 批，共 {total_tsim_n} 题）",
            tsim_complete,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
