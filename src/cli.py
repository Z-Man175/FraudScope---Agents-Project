"""FraudScope command line: run the whole pipeline, check its status, serve the dashboard.

    python -m src.cli run                     # every stage, in order, on data/raw/paysim dataset.csv
    python -m src.cli run --from anomaly      # resume from a stage
    python -m src.cli run --only evaluate --n-runs 3 --chain web3
    python -m src.cli status                  # which stages have run, and their outputs
    python -m src.cli serve                   # API + dashboard on http://127.0.0.1:8000

Stages (owner):
    scenarios   synthetic fraud + look-alike scenarios, account_chain held out   (Youssef)
    split       audit, clean, merge scenarios, time split train/val/test         (Ziad)
    features    leak-free rolling features                                       (Ziad)
    anomaly     isolation forest + gradient boosting, Setup A                    (Ziad)
    pattern     bursts, repeated recipients, account chains                      (Youssef)
    ranking     blend anomaly + pattern into top-K candidates                    (Ziad, Youssef)
    evaluate    Setups A-D with investigator, reviewer and verified memory      (Rina, Freedy, Jana)
    integrity   tamper, write-path and overhead checks on the chain             (Jana)

Every stage reads and writes under one workspace folder (default: the repository), so a scratch
workspace never mixes with the real data. Progress goes to <workspace>/outputs/pipeline_status.json
and the log to <workspace>/outputs/logs/pipeline.log; the dashboard reads both.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

STAGES = ["scenarios", "split", "features", "anomaly", "pattern", "ranking", "evaluate", "integrity"]
DEFAULT_STAGES = STAGES[:-1]  # integrity needs a chain node; run it explicitly
OWNERS = {
    "scenarios": "Youssef", "split": "Ziad", "features": "Ziad", "anomaly": "Ziad", "pattern": "Youssef",
    "ranking": "Ziad + Youssef", "evaluate": "Rina + Freedy + Jana", "integrity": "Jana",
}
DESCRIPTIONS = {
    "scenarios": "Synthetic fraud and look-alike scenarios (account_chain held out)",
    "split": "Audit, clean, merge scenarios and split by time (train <= 480, val <= 600)",
    "features": "Leak-free rolling account features",
    "anomaly": "Isolation forest + gradient boosting (Setup A)",
    "pattern": "Bursts, repeated recipients and account chains",
    "ranking": "Blend anomaly and pattern scores into the top-K candidates",
    "evaluate": "Setups A-D: investigator, reviewer and verified memory",
    "integrity": "Tamper, write-path and overhead checks against the chain",
}


def workspace_root() -> Path:
    return Path(os.environ.get("FRAUDSCOPE_WORKSPACE") or REPO_ROOT).resolve()


@dataclass
class Workspace:
    root: Path

    @property
    def raw(self) -> Path: return self.root / "data" / "raw"
    @property
    def processed(self) -> Path: return self.root / "data" / "processed"
    @property
    def outputs(self) -> Path: return self.root / "outputs"
    @property
    def anomaly(self) -> Path: return self.outputs / "anomaly"
    @property
    def pattern(self) -> Path: return self.outputs / "pattern"
    @property
    def ranking(self) -> Path: return self.outputs / "ranking"
    @property
    def results(self) -> Path: return self.root / "reports" / "results"
    @property
    def eval_results(self) -> Path:
        """Where the dashboard reads the evaluation from: $FRAUDSCOPE_RESULTS_DIR, else reports/results
        when the pipeline's evaluate stage wrote there, else the newest finished run folder inside it
        (e.g. reports/results/qwen_test_k60)."""
        env = os.environ.get("FRAUDSCOPE_RESULTS_DIR")
        if env:
            return Path(env) if Path(env).is_absolute() else self.root / env
        if (self.results / "evaluation_summary.json").exists():
            return self.results
        runs = [d for d in self.results.glob("*/") if (d / "evaluation_summary.json").exists() and (d / "metrics_summary.csv").exists()]
        return max(runs, key=lambda d: (d / "evaluation_summary.json").stat().st_mtime) if runs else self.results
    @property
    def csv(self) -> Path: return self.raw / "paysim dataset.csv"
    @property
    def synthetic(self) -> Path: return self.raw / "synthetic_scenarios.parquet"
    @property
    def status_file(self) -> Path: return self.outputs / "pipeline_status.json"
    @property
    def log_file(self) -> Path: return self.outputs / "logs" / "pipeline.log"

    def stage_outputs(self, stage: str) -> list[Path]:
        return {
            "scenarios": [self.synthetic, self.processed / "synthetic_scenarios_meta.parquet"],
            "split": [self.processed / f"{s}_raw_clean.parquet" for s in ("train", "val", "test")],
            "features": [self.processed / f"{s}_features.parquet" for s in ("train", "val", "test")],
            "anomaly": [self.anomaly / f"{s}_anomaly_scores.parquet" for s in ("val", "test")] + [self.anomaly / "anomaly_metadata.json"],
            "pattern": [self.pattern / f"{s}_pattern_flags.parquet" for s in ("train", "val", "test")],
            "ranking": [self.ranking / f"{s}_top_k_candidates.parquet" for s in ("val", "test")],
            "evaluate": [self.eval_results / "evaluation_summary.json", self.eval_results / "metrics_summary.csv"],
            "integrity": [self.results / "integrity_results.json"],
        }[stage]


# ---------------------------------------------------------------------------- status

def read_status(ws: Workspace) -> dict:
    if ws.status_file.exists():
        try:
            return json.loads(ws.status_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"stages": {}}


def _write_status(ws: Workspace, status: dict) -> None:
    ws.status_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = ws.status_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    tmp.replace(ws.status_file)


def _run_alive(ws: Workspace) -> bool:
    """A stage marked running only counts while the process that started it still exists."""
    pid = (read_status(ws).get("run") or {}).get("pid")
    if not pid:
        return False
    try:
        import psutil

        return psutil.pid_exists(int(pid))
    except ImportError:
        return True


def stage_overview(ws: Workspace) -> list[dict]:
    st = read_status(ws).get("stages", {})
    out = []
    for name in STAGES:
        files = ws.stage_outputs(name)
        present = all(f.exists() for f in files)
        rec = dict(st.get(name, {}))
        if rec.get("status") == "running" and not _run_alive(ws):
            rec["status"] = "done" if present else "interrupted"
        if not rec.get("status"):
            rec["status"] = "done" if present else "pending"
        out.append({"stage": name, "owner": OWNERS[name], "description": DESCRIPTIONS[name],
                    "outputs_present": present, **rec})
    return out


# ---------------------------------------------------------------------------- stages

def _stage_scenarios(ws: Workspace, a: argparse.Namespace) -> None:
    from src.data.scenarios import save_scenarios

    save_scenarios(out_parquet=ws.synthetic, out_csv=ws.processed / "synthetic_scenarios_meta.csv",
                   out_meta_parquet=ws.processed / "synthetic_scenarios_meta.parquet", seed=a.seed)


def _stage_split(ws: Workspace, a: argparse.Namespace) -> None:
    from src.data.Inspect_and_split import clean_and_split, load_and_audit

    csv = Path(a.csv) if a.csv else ws.csv
    if not csv.exists():
        raise FileNotFoundError(
            f"PaySim CSV not found at {csv}. Download the PaySim dataset (Kaggle: 'Synthetic Financial "
            f"Datasets For Fraud Detection') and save it as {ws.csv}"
        )
    df = load_and_audit(csv)
    clean_and_split(df, ws.processed, extra_transactions_path=ws.synthetic if ws.synthetic.exists() else None)


def _stage_features(ws: Workspace, a: argparse.Namespace) -> None:
    from src.data.features import build_features

    build_features(ws.processed)


def _stage_anomaly(ws: Workspace, a: argparse.Namespace) -> None:
    from src.agents.anomaly_agent import run_anomaly_agent

    run_anomaly_agent(ws.processed, ws.anomaly)


def _stage_pattern(ws: Workspace, a: argparse.Namespace) -> None:
    from src.agents.pattern_agent import run_pattern_agent

    run_pattern_agent(processed_dir=ws.processed, out_dir=ws.pattern, splits=("train", "val", "test"))


def _stage_ranking(ws: Workspace, a: argparse.Namespace) -> None:
    from src.agents.ranking import run_ranking

    run_ranking(anomaly_dir=ws.anomaly, pattern_dir=ws.pattern, out_dir=ws.ranking, top_k=a.top_k)


def _stage_evaluate(ws: Workspace, a: argparse.Namespace) -> None:
    from src.evaluation.harness import HarnessConfig, run_evaluation

    cfg = HarnessConfig(
        n_runs=a.n_runs, split=a.split, max_k=a.max_k, chain=a.chain, chain_network=a.network,
        embedder=a.embedder, data_dir=ws.processed, anomaly_dir=ws.anomaly, ranking_dir=ws.ranking,
        pattern_dir=ws.pattern, out_dir=ws.results,
    )
    res = run_evaluation(cfg)
    print(json.dumps({k: res[k] for k in ("n_eval", "n_fraud", "n_candidates", "llm_modes")}, default=str))


def _stage_integrity(ws: Workspace, a: argparse.Namespace) -> None:
    from src.evaluation.integrity_eval import run_integrity_eval

    run_integrity_eval(a.chain, a.integrity_cases, a.network, ws.results)


RUNNERS: dict[str, Callable[[Workspace, argparse.Namespace], None]] = {
    "scenarios": _stage_scenarios, "split": _stage_split, "features": _stage_features,
    "anomaly": _stage_anomaly, "pattern": _stage_pattern, "ranking": _stage_ranking,
    "evaluate": _stage_evaluate, "integrity": _stage_integrity,
}


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s: str) -> int:
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)

    def flush(self) -> None:
        for st in self.streams:
            st.flush()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_stages(ws: Workspace, stages: list[str], a: argparse.Namespace) -> bool:
    ws.log_file.parent.mkdir(parents=True, exist_ok=True)
    status = read_status(ws)
    status.setdefault("stages", {})
    status["run"] = {"started": _now(), "stages": stages, "state": "running", "pid": os.getpid()}
    for s in stages:
        status["stages"][s] = {"status": "queued"}
    _write_status(ws, status)

    ok = True
    with ws.log_file.open("a", encoding="utf-8") as log:
        tee = _Tee(sys.__stdout__, log)
        for name in stages:
            status["stages"][name] = {"status": "running", "started": _now()}
            _write_status(ws, status)
            print(f"\n=== [{name}] {DESCRIPTIONS[name]} ({OWNERS[name]}) ===", file=tee)
            t0 = time.perf_counter()
            try:
                with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
                    RUNNERS[name](ws, a)
                status["stages"][name] = {"status": "done", "started": status["stages"][name]["started"],
                                          "finished": _now(), "seconds": round(time.perf_counter() - t0, 1)}
                print(f"=== [{name}] done in {time.perf_counter() - t0:.1f}s ===", file=tee)
            except Exception as exc:  # report and stop: later stages depend on this one
                ok = False
                status["stages"][name] = {"status": "failed", "started": status["stages"][name]["started"],
                                          "finished": _now(), "seconds": round(time.perf_counter() - t0, 1),
                                          "error": f"{type(exc).__name__}: {exc}"}
                print(traceback.format_exc(), file=tee)
                print(f"=== [{name}] FAILED: {exc} ===", file=tee)
                for later in stages[stages.index(name) + 1:]:
                    status["stages"][later] = {"status": "skipped"}
            _write_status(ws, status)
            if not ok:
                break
    status["run"].update(state="done" if ok else "failed", finished=_now())
    _write_status(ws, status)
    return ok


def _select(a: argparse.Namespace) -> list[str]:
    if a.only:
        return [s for s in STAGES if s in a.only]
    stages = list(DEFAULT_STAGES)
    if a.with_integrity:
        stages.append("integrity")
    if a.from_stage:
        stages = stages[stages.index(a.from_stage):]
    return stages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m src.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workspace", type=Path, default=None, help="data/outputs root (default: the repository)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run pipeline stages")
    r.add_argument("--only", nargs="+", choices=STAGES)
    r.add_argument("--from", dest="from_stage", choices=STAGES)
    r.add_argument("--with-integrity", action="store_true", help="also run the chain integrity checks")
    r.add_argument("--csv", default=None, help="PaySim CSV (default: <workspace>/data/raw/paysim dataset.csv)")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--top-k", type=int, default=None, help="investigation budget (default: ranking.py's)")
    r.add_argument("--split", choices=["val", "test"], default="test")
    r.add_argument("--n-runs", type=int, default=1)
    r.add_argument("--max-k", type=int, default=None)
    r.add_argument("--chain", choices=["memory", "web3"], default="memory")
    r.add_argument("--network", default="localhost")
    r.add_argument("--embedder", choices=["minilm", "hashing"], default="minilm")
    r.add_argument("--integrity-cases", type=int, default=100)

    sub.add_parser("status", help="show stage status")

    sv = sub.add_parser("serve", help="start the API and dashboard")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--reload", action="store_true")

    a = p.parse_args(argv)
    if a.workspace:
        os.environ["FRAUDSCOPE_WORKSPACE"] = str(a.workspace.resolve())
    ws = Workspace(workspace_root())

    if a.cmd == "run":
        if a.top_k is None:
            from src.agents.ranking import DEFAULT_TOP_K

            a.top_k = DEFAULT_TOP_K
        return 0 if run_stages(ws, _select(a), a) else 1
    if a.cmd == "status":
        for s in stage_overview(ws):
            extra = f"  {s.get('seconds', '')}s" if s.get("seconds") else ""
            print(f"{s['stage']:<10} {s['status']:<8} {s['owner']:<22}{extra}  {s.get('error', '')}")
        return 0
    if a.cmd == "serve":
        import threading

        import uvicorn

        from src.orchestrator import llm_client as L

        # the dashboard uses the team's LLM from .env too; on stage a failed call falls back to the
        # deterministic stub (flagged on the case) instead of breaking the page, so no strict mode here
        os.environ.setdefault(L.ENV_STRICT, "0")
        # investigator on the LLM, reviewer on its deterministic rules (see src/reviewer/llm_reviewer.py);
        # set FRAUDSCOPE_REVIEWER_MODE=llm to put the reviewer on the LLM too
        os.environ.setdefault("FRAUDSCOPE_REVIEWER_MODE", "rules")
        L.load_dotenv()
        if os.environ.get(L.ENV_ENDPOINT):
            def _warm() -> None:  # wake the serverless endpoint so the first investigation is not a cold start
                try:
                    name = L._remote_model(os.environ[L.ENV_ENDPOINT], os.environ.get(L.ENV_KEY), 240.0)
                    print(f"LLM endpoint ready: {name}", flush=True)
                except Exception as exc:
                    print(f"LLM endpoint not reachable yet ({type(exc).__name__}); investigations use the offline stub until it is", flush=True)

            threading.Thread(target=_warm, daemon=True).start()
        uvicorn.run("src.api.app:app", host=a.host, port=a.port, reload=a.reload)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
