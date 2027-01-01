"""Results tables (CSV + Markdown) and charts for the final report.

Charts are static PNGs for the written report, so every chart has a table twin
(identity is never carried by color alone) and bars carry direct value labels.
Series colors follow a fixed categorical order (validated for CVD separation):
A blue, B orange, C aqua, D_memory_off yellow, D magenta.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SETUP_ORDER = ["A", "B", "C", "D_memory_off", "D"]
SETUP_LABEL = {
    "A": "A  single classifier",
    "B": "B  agents, no reviewer",
    "C": "C  agents + reviewer",
    "D_memory_off": "D  memory off",
    "D": "D  full system",
}
SERIES = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D_memory_off": "#f2a600", "D": "#ee7fac"}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
MAIN_METRICS = ["precision", "recall", "f1", "fpr", "pr_auc"]


def _fmt(mean: float, std: float) -> str:
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "n/a"
    return f"{mean:.3f} ± {std:.3f}" if std and std > 0 else f"{mean:.3f}"


def markdown_table(summary_df: pd.DataFrame, subset: str, metrics: list[str]) -> str:
    df = summary_df[summary_df["subset"] == subset]
    head = "| Setup | " + " | ".join(metrics) + " |\n|---|" + "---|" * len(metrics) + "\n"
    rows = []
    for setup in SETUP_ORDER:
        r = df[df["setup"] == setup]
        if r.empty:
            continue
        r = r.iloc[0]
        cells = [_fmt(r.get(f"{m}_mean", np.nan), r.get(f"{m}_std", 0.0)) for m in metrics]
        rows.append(f"| {SETUP_LABEL[setup]} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_metrics_by_setup(summary_df: pd.DataFrame, path: Path, subset: str = "all") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = summary_df[summary_df["subset"] == subset]
    setups = [s for s in SETUP_ORDER if s in set(df["setup"])]
    metrics = [m for m in MAIN_METRICS if f"{m}_mean" in df.columns]
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    width = 0.8 / max(len(setups), 1)
    x = np.arange(len(metrics))
    for i, s in enumerate(setups):
        r = df[df["setup"] == s].iloc[0]
        means = [float(r.get(f"{m}_mean", np.nan)) for m in metrics]
        stds = [float(r.get(f"{m}_std", 0.0) or 0.0) for m in metrics]
        pos = x + (i - (len(setups) - 1) / 2) * width
        ax.bar(pos, means, width * 0.92, color=SERIES[s], label=SETUP_LABEL[s], edgecolor="white", linewidth=1)
        ax.errorbar(pos, means, yerr=stds, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
        for p, m in zip(pos, means):
            if not np.isnan(m):
                ax.text(p, m + 0.015, f"{m:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, [m.upper().replace("_", "-") if m in {"fpr", "pr_auc"} else m.capitalize() for m in metrics], color=TEXT)
    ax.set_ylim(0, 1.08)
    ax.set_title(f"Detection metrics by setup ({subset}), mean ± std over runs", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_memory_test(summary_df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subsets = [s for s in ("all", "seen_pattern_fraud", "held_out_pattern_fraud") if s in set(summary_df["subset"])]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    x = np.arange(len(subsets))
    for i, s in enumerate(["D_memory_off", "D"]):
        vals, errs = [], []
        for sub in subsets:
            r = summary_df[(summary_df["setup"] == s) & (summary_df["subset"] == sub)]
            vals.append(float(r["recall_mean"].iloc[0]) if not r.empty else np.nan)
            errs.append(float(r["recall_std"].iloc[0] or 0.0) if not r.empty else 0.0)
        pos = x + (i - 0.5) * 0.36
        ax.bar(pos, vals, 0.33, color=SERIES[s], label=SETUP_LABEL[s], edgecolor="white", linewidth=1)
        ax.errorbar(pos, vals, yerr=errs, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=2)
        for p, v in zip(pos, vals):
            if not np.isnan(v):
                ax.text(p, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    names = {"all": "All test fraud", "seen_pattern_fraud": "Patterns seen in memory", "held_out_pattern_fraud": "Held-out pattern"}
    ax.set_xticks(x, [names[s] for s in subsets], color=TEXT)
    ax.set_ylim(0, 1.1)
    ax.set_title("Memory-improvement test: recall with vs without memory", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pr_curves(y: np.ndarray, scores: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    if y.sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(6.4, 5), dpi=150)
    for s in SETUP_ORDER:
        if s not in scores:
            continue
        p, r, _ = precision_recall_curve(y, scores[s])
        ax.plot(r, p, color=SERIES[s], linewidth=2, label=SETUP_LABEL[s])
    ax.set_xlabel("Recall", color=TEXT2)
    ax.set_ylabel("Precision", color=TEXT2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curves (run 0)", loc="left", color=TEXT, fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_report(out: Path, summary_df: pd.DataFrame, runs_df: pd.DataFrame, result: dict[str, Any],
                 y: np.ndarray, scores_run0: dict[str, np.ndarray]) -> Path:
    out = Path(out)
    ks = [c.removesuffix("_mean") for c in summary_df.columns if c.startswith("precision_at_") and c.endswith("_mean")]
    md = ["# FraudScope evaluation results\n"]
    modes = result.get("llm_modes") or []
    if modes == ["deterministic_stub"] or "deterministic_stub" in modes:
        md.append("> **Note:** the LLM calls were answered by the offline deterministic stub, not a real model. "
                  "Repeated-run variability is therefore zero and agent results are placeholders until the team's LLM is plugged in.\n")
    md.append(f"Test transactions: {result['n_eval']:,} (fraud: {result['n_fraud']:,}); ranked candidates investigated: {result['n_candidates']:,}.\n")
    md.append("## Main comparison (all test transactions)\n")
    md.append(markdown_table(summary_df, "all", ["precision", "recall", "f1", "fpr", "pr_auc", "alerts_per_confirmed_fraud"]))
    if ks:
        md.append("\n## Precision@K\n")
        md.append(markdown_table(summary_df, "all", ks))
    md.append("\n## Memory-improvement test (recall)\n")
    md.append("Memory seeded from confirmed training-period cases and frozen for the test. "
              "The held-out pattern was never in memory.\n\n")
    for sub in ("seen_pattern_fraud", "held_out_pattern_fraud", "lookalike_legit"):
        if sub in set(summary_df["subset"]):
            metric = ["fpr", "alerts"] if sub == "lookalike_legit" else ["recall", "tp", "fn"]
            md.append(f"**{sub}**\n\n" + markdown_table(summary_df[summary_df["setup"].isin(["C", "D_memory_off", "D"])], sub, metric) + "\n")
    if result.get("stats"):
        md.append("## Statistical checks (run 0)\n\n| Comparison | ΔF1 (B−A) | 95% CI | bootstrap p | McNemar p |\n|---|---|---|---|---|\n")
        for name, st in result["stats"].items():
            b, m = st["bootstrap_f1"], st["mcnemar"]
            md.append(f"| {name} | {b['diff']:+.4f} | [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}] | {b['p_value']:.3f} | {m['p_value']:.3f} |\n")
    if result.get("explanation_quality"):
        md.append("\n## Explanation quality (rubric, mean over investigated cases)\n\n"
                  "Grounded: every cited number/memory claim matches the case's own data. Consistent: the claim points "
                  "the same way as the evidence. Memory used correctly: cited memory cases were really retrieved and "
                  "passed the hash check (only cases that cite memory). Traceability, not truth.\n\n"
                  "| Setup | Cases | Grounded | Consistent | Memory used correctly | Cases citing memory |\n|---|---|---|---|---|---|\n")
        for setup, q in result["explanation_quality"].items():
            def f(k):
                v = q.get(k, {})
                return "n/a" if v.get("mean") != v.get("mean") else _fmt(v["mean"], v["std"])
            md.append(f"| {setup} | {q['expl_cases']['mean']:.0f} | {f('expl_grounded')} | {f('expl_consistent')} | "
                      f"{f('expl_memory_ok')} | {q['expl_memory_cases']['mean']:.0f} |\n")
    if result.get("replay"):
        r = result["replay"]
        md.append(f"\n## Replay consistency\n\nSetup D re-run with seed {r['seed']}: {r['identical_cases']}/{r['cases']} cases identical "
                  f"({r['replay_consistency']:.1%}).\n")
    md.append(_extra_sections(out, summary_df, result))
    md.append("\n## Charts\n\n![metrics](metrics_by_setup.png)\n\n![memory](memory_test.png)\n\n![pr](pr_curves.png)\n")
    (out / "RESULTS.md").write_text("".join(md), encoding="utf-8")

    try:
        plot_metrics_by_setup(summary_df, out / "metrics_by_setup.png")
        plot_memory_test(summary_df, out / "memory_test.png")
        plot_pr_curves(y, scores_run0, out / "pr_curves.png")
    except ImportError:
        pass
    return out / "RESULTS.md"


def _extra_sections(out: Path, summary_df: pd.DataFrame, result: dict[str, Any]) -> str:
    """Workload, review ceiling, equal-recall false alarms, call budget, and the dated comparison."""
    md: list[str] = []
    alls = summary_df[summary_df["subset"] == "all"].set_index("setup")
    n_legit = result["n_eval"] - result["n_fraud"]
    md.append(f"\n## Workload and review quality (units; n = {result['n_eval']:,} test transactions, {n_legit:,} legitimate)\n\n"
              "| Setup | Alerts per confirmed fraud (alerts/fraud) | False alarms per 1,000 legitimate | Missed fraud below K (count) | "
              "Reviewed fraud wrongly dismissed (share; ceiling 5%) |\n|---|---|---|---|---|\n")
    for setup in [s for s in SETUP_ORDER if s in alls.index]:
        r = alls.loc[setup]
        g = lambda k: r.get(f"{k}_mean", float("nan"))
        dis = g("fraud_dismissal_rate")
        dis_txt = "n/a" if pd.isna(dis) else f"{dis:.1%} {'✓' if dis <= 0.05 else '✗ over ceiling'}"
        md.append(f"| {SETUP_LABEL.get(setup, setup)} | {g('alerts_per_confirmed_fraud'):.2f} | {g('false_alarms_per_1000_legit'):.2f} | "
                  f"{g('missed_fraud_below_k'):.0f} | {dis_txt} |\n")
    eq = result.get("equal_recall") or {}
    for name, block in eq.items():
        md.append(f"\n## False alarms at equal recall ({name.replace('_', ' ')}: recall {block['target_recall']:.3f})\n\n"
                  "| Setup | False alarms (count) | Per 1,000 legitimate |\n|---|---|---|\n")
        for setup in [s for s in SETUP_ORDER if s in block]:
            v = block[setup]
            fa = "not reachable" if v["false_alarms"] != v["false_alarms"] else f"{v['false_alarms']:.0f}"
            per = "–" if v["false_alarms_per_1000_legit"] != v["false_alarms_per_1000_legit"] else f"{v['false_alarms_per_1000_legit']:.2f}"
            md.append(f"| {SETUP_LABEL.get(setup, setup)} | {fa} | {per} |\n")
    bu = result.get("llm_call_budget") or {}
    if bu:
        md.append("\n## LLM call budget per case\n\n| Scope | Cases | Mean calls | Max calls | Budget | Cases that hit it | Calls blocked |\n"
                  "|---|---|---|---|---|---|---|\n")
        for scope, st in bu.items():
            md.append(f"| {scope} | {st['cases']:.0f} | {st['mean_calls_per_case']:.2f} | {st['max_calls_per_case']:.0f} | "
                      f"{st['budget']:.0f} | {st['cases_hitting_budget']:.0f} | {st['blocked_calls']:.0f} |\n")
    comp_info = result.get("comparison_with_prior")
    comp_path = out / "comparison_with_prior.csv"
    if comp_info and comp_path.exists():
        comp = pd.read_csv(comp_path)
        comp = comp[comp["subset"] == "all"]
        md.append(f"\n## Comparison with the dated prior run ({comp_info.get('prior_date') or 'date unknown'}, "
                  f"LLM: {', '.join(comp_info.get('prior_llm_modes') or ['?'])})\n\nSame split, candidates, K, seeds and oracle; "
                  "only what the run says changed.\n\n| Setup | Metric | Prior | Now | Change |\n|---|---|---|---|---|\n")
        for r in comp.itertuples():
            md.append(f"| {SETUP_LABEL.get(r.setup, r.setup)} | {r.metric} | {r.prior:.3f} | {r.current:.3f} | {r.change:+.3f} |\n")
    return "".join(md)


def write_integrity_report(out: Path, result: dict[str, Any], stem: str = "INTEGRITY") -> Path:
    """Writes `<stem>.md` and `<stem>.json` (`INTEGRITY` for Hardhat, `INTEGRITY_besu` for Besu)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    json_name = "integrity_results.json" if stem == "INTEGRITY" else f"{stem.lower()}_results.json"
    (out / json_name).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    md = [f"# Blockchain integrity results ({result['chain']})\n\n"]
    if result.get("vector_search"):
        md.append(f"Storage: SQLite; semantic search: **{result['vector_search']}**.\n\n")
    if result["chain"] == "in_memory_mirror":
        md.append("> Run against the in-memory mirror of the contract rules. Re-run with `--chain web3` "
                  "for numbers that reflect the real contract (overhead especially).\n\n")
    md.append("## Tamper detection\n\n| Tampering | Cases tampered | Detected | Detection rate | False alarms on untouched rows |\n|---|---|---|---|---|\n")
    for t in result["tamper"]:
        md.append(f"| {t['kind']} | {t['tampered']} | {t['detected']} | {t['detection_rate']:.1%} | {t['false_alarms']} |\n")
    md.append("\n## Write-path checks\n\n| Check | Expected | Result |\n|---|---|---|\n")
    for c in result["write_checks"]:
        md.append(f"| {c['check']} | {c['expected']} | {'PASS' if c['passed'] else 'FAIL'} ({c['observed']}) |\n")
    o = result["overhead"]
    md.append("\n## Overhead (reported separately from detection quality)\n\n| | Integrity off | Chain | Overhead |\n|---|---|---|---|\n")
    md.append(f"| Write, ms/case | {o['write_ms_off']:.2f} | {o['write_ms_chain']:.2f} | {o['write_ms_chain'] - o['write_ms_off']:+.2f} |\n")
    md.append(f"| Read (retrieve top-5), ms/query | {o['read_ms_off']:.2f} | {o['read_ms_chain']:.2f} | {o['read_ms_chain'] - o['read_ms_off']:+.2f} |\n")
    md.append(f"| Full integrity sweep, ms | n/a | {o['sweep_ms']:.1f} | |\n")
    md.append("\nA matching hash proves consistency with an anchored version, not that the evidence or the fraud "
              "conclusion was true. An altered record submitted before anchoring is not exposed by its hash.\n")
    (out / f"{stem}.md").write_text("".join(md), encoding="utf-8")
    return out / f"{stem}.md"
