"""FraudScope evaluation harness: Setups A-D on the test period + memory-improvement test.

    A  single classifier (Ziad's gradient boosting, `setup_a_pred`)
    B  agents without reviewer           (run_pipeline setup="B")
    C  agents with reviewer              (run_pipeline setup="C")
    D_memory_off  full pipeline, memory disabled (memory on/off control)
    D  full system: reviewer + verified memory + blockchain integrity

Memory protocol (implementation brief p.1 section 04):
    - seed memory from CONFIRMED TRAINING-PERIOD cases only
    - freeze it for the main test (no writes during the test)
    - the held-out fraud pattern (default `account_chain`) is never in memory; its test
      cases are reported separately so the memory claim can be checked on unseen patterns
    - an optional sequential-update experiment (memory writes during test) is reported
      separately and never mixed into the main table

How agent outputs become predictions (documented so the comparison is fair):
    - Setup B (no reviewer): alert if case confidence >= `b_alert_threshold`
    - Setups C/D: alert if APPROVED_FOR_ALERT, or ESCALATED when `escalate_counts_as_alert`
    - transactions outside the ranked top-K are never alerts (pred 0, score 0)
    - ranking score for PR-AUC / precision@K = 0.5 * alert + 0.5 * case confidence

Run:  python -m src.evaluation.harness --n-runs 3 --chain memory
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from src.chain.backend import ChainBackend, InMemoryChain
from src.evaluation.budget import BudgetedClient
from src.evaluation.metrics import (
    compare_with_prior,
    false_alarms_at_recall,
    review_dismissal,
    RetrievalLog,
    detection_metrics,
    explanation_quality,
    mcnemar,
    paired_bootstrap,
    summarize_runs,
)
from src.memory.embeddings import get_embedder
from src.memory.policy import MemoryPolicy, ScoringWeights
from src.memory.store import VerifiedMemory
from src.orchestrator.llm_client import LLMClient, LLMConfig
from src.orchestrator.pipeline import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
HISTORY_COLS = ["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud"]
VERIFIER_ID = "ground_truth_oracle"


@dataclass
class HarnessConfig:
    split: str = "test"
    n_runs: int = 3
    base_seed: int = 42
    max_k: int | None = None
    ks: tuple[int, ...] = (50, 100, 200, 500)
    held_out_pattern: str = "account_chain"
    b_alert_threshold: float = 0.5
    escalate_counts_as_alert: bool = True
    chain: str = "memory"  # memory | web3
    chain_network: str = "localhost"
    database_url: str | None = None  # default: one SQLite file per run under out_dir
    embedder: str = "minilm"
    seed_n_fraud: int = 200
    seed_n_legit: int = 400
    sequential_experiment: bool = False
    call_budget: int = 5  # LLM calls per case (investigator + reviewer, retries included); 0 = unlimited
    compare_to: Path | None = None  # a prior run's folder (metrics_summary.csv) to compare against
    run_tag: str = "run"
    replay_check: bool = True
    n_bootstrap: int = 2000
    data_dir: Path = REPO_ROOT / "data" / "processed"
    anomaly_dir: Path = REPO_ROOT / "outputs" / "anomaly"
    ranking_dir: Path = REPO_ROOT / "outputs" / "ranking"
    pattern_dir: Path = REPO_ROOT / "outputs" / "pattern"
    out_dir: Path = REPO_ROOT / "reports" / "results"
    weights: ScoringWeights = field(default_factory=ScoringWeights)


@dataclass
class HarnessInputs:
    eval_df: pd.DataFrame  # every transaction of the split: txn_id, isFraud, setup_a_pred, setup_a_gb_prob
    candidates: pd.DataFrame  # ranked top-K for the split
    history: pd.DataFrame  # all transactions the agents may look back on (labels stripped by pipeline)
    seed_candidates: pd.DataFrame  # confirmed training-period cases to seed memory
    scenario_meta: pd.DataFrame | None = None  # txn_id, pattern_name, is_lookalike, held_out_candidate


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def _read(path: Path, cols: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the data/anomaly/pattern/ranking scripts first (see docs/JANA_SETUP.md).")
    df = pd.read_parquet(path)
    return df[[c for c in cols if c in df.columns]] if cols else df


def build_seed_candidates(
    train_df: pd.DataFrame,
    n_fraud: int,
    n_legit: int,
    seed: int,
    exclude_txn_ids: set[str],
    pattern_flags: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Confirmed training-period cases for seeding memory.

    All frauds are eligible; legitimate cases are drawn from TRANSFER / CASH_OUT (the types
    alerts come from) so memory also contains confirmed false-alarm look-alikes.
    """
    rng = np.random.default_rng(seed)
    df = train_df[~train_df["txn_id"].astype(str).isin(exclude_txn_ids)]
    fraud = df[df["isFraud"] == 1]
    legit = df[(df["isFraud"] == 0) & (df["type"].isin(["TRANSFER", "CASH_OUT"]))]
    if pattern_flags is not None and "pattern_score" in pattern_flags.columns:
        # up to half of the legitimate seeds are pattern-flagged look-alikes (confirmed false alarms)
        flagged = pattern_flags.loc[pattern_flags["pattern_score"] > 0, "txn_id"].astype(str).tolist()
        is_flagged = legit["txn_id"].astype(str).isin(flagged)
        legit_flagged, legit_plain = legit[is_flagged], legit[~is_flagged]
        take_flagged = min(len(legit_flagged), n_legit // 2)
        take_plain = min(n_legit - take_flagged, len(legit_plain))
        legit_pick = pd.concat([
            legit_flagged.sample(n=take_flagged, random_state=int(rng.integers(1 << 31))),
            legit_plain.sample(n=take_plain, random_state=int(rng.integers(1 << 31))),
        ])
    else:
        legit_pick = legit.sample(n=min(n_legit, len(legit)), random_state=int(rng.integers(1 << 31)))
    fraud_pick = fraud.sample(n=min(n_fraud, len(fraud)), random_state=int(rng.integers(1 << 31)))
    out = pd.concat([fraud_pick, legit_pick]).sort_values(["step", "txn_id"]).reset_index(drop=True)
    if pattern_flags is not None:
        keep = [c for c in ("txn_id", "pattern_score", "pattern_types", "pattern_flag_count", "pattern_reasons") if c in pattern_flags.columns]
        out = out.merge(pattern_flags[keep], on="txn_id", how="left")
    return out


def load_inputs(cfg: HarnessConfig) -> HarnessInputs:
    split = cfg.split
    eval_df = _read(cfg.anomaly_dir / f"{split}_anomaly_scores.parquet")
    candidates = _read(cfg.ranking_dir / f"{split}_top_k_candidates.parquet")
    parts = [_read(cfg.data_dir / f"{s}_raw_clean.parquet", HISTORY_COLS) for s in ("train", "val", "test")]
    history = pd.concat(parts, ignore_index=True)
    meta_path = cfg.data_dir / "synthetic_scenarios_meta.parquet"
    meta = pd.read_parquet(meta_path) if meta_path.exists() else None
    held = set(meta.loc[meta["pattern_name"] == cfg.held_out_pattern, "txn_id"].astype(str)) if meta is not None else set()
    flags_path = cfg.pattern_dir / "train_pattern_flags.parquet"
    flags = pd.read_parquet(flags_path) if flags_path.exists() else None
    seed_cands = build_seed_candidates(parts[0], cfg.seed_n_fraud, cfg.seed_n_legit, cfg.base_seed, held, flags)
    return HarnessInputs(eval_df=eval_df, candidates=candidates, history=history, seed_candidates=seed_cands, scenario_meta=meta)


# ---------------------------------------------------------------------------
# Oracle, memory, predictions
# ---------------------------------------------------------------------------

def make_oracle(labels: Mapping[str, int]) -> Callable[[str, str], dict[str, Any] | None]:
    """Ground-truth confirmation (testing only). Never derived from the reviewer verdict."""

    def oracle(txn_id: str, case_id: str) -> dict[str, Any] | None:
        if txn_id not in labels:
            return None
        return {"final_label": int(labels[txn_id]), "label_source": "ground_truth_oracle", "verifier": VERIFIER_ID}

    return oracle


def make_chain(cfg: HarnessConfig) -> ChainBackend:
    if cfg.chain == "web3":
        from src.chain.client import Web3Chain

        # each memory store gets its own verifier key so runs never reconcile each other's records
        return Web3Chain.with_fresh_verifier(network=cfg.chain_network)
    return InMemoryChain(verifiers={VERIFIER_ID})


def make_memory(cfg: HarnessConfig, run_tag: str, held_out_txn_ids: set[str], chain: ChainBackend | None = None) -> VerifiedMemory:
    url = cfg.database_url or f"sqlite:///{(cfg.out_dir / 'memory' / f'{run_tag}.db').as_posix()}"
    if url.startswith("sqlite:///"):
        p = Path(url.removeprefix("sqlite:///"))
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()
    if chain is None and cfg.chain != "web3":
        # a file-backed mirror instead of a purely in-process one, so the dashboard can still verify this
        # memory against its anchors after the run ends (same contract rules; it is a local file, not a chain)
        from src.chain.backend import FileMirrorChain

        chain_file = cfg.out_dir / "memory" / f"{run_tag}.chain.jsonl"
        chain_file.parent.mkdir(parents=True, exist_ok=True)
        if chain_file.exists():
            chain_file.unlink()
        chain = FileMirrorChain(chain_file, verifiers={VERIFIER_ID})
    policy = MemoryPolicy(
        excluded_patterns={cfg.held_out_pattern},
        excluded_txn_ids=held_out_txn_ids,
        authorized_verifiers={VERIFIER_ID, "confirmation_oracle"},
    )
    # record IDs are HMAC(case_id): give each run its own key so runs never collide on a shared chain
    org_key = hashlib.sha256(f"fraudscope-eval-{run_tag}".encode()).digest()
    return VerifiedMemory(url, chain=chain or make_chain(cfg), embedder=get_embedder(cfg.embedder),
                          policy=policy, weights=cfg.weights, org_key=org_key)


def reviewer_with(client: Any, candidates: pd.DataFrame | None = None) -> Callable[..., Any]:
    """The team's reviewer, using the harness's client: one log, one budget, one seed per run.

    Speed only, same verdicts: the reviewer's code half reads (a) the sender's own past rows and
    (b) for cold-start senders, all past rows of the same type (its `peer_df`). Instead of making it
    scan all ~6M past rows per case, it gets (a) from the investigator's cached account index and
    the full past frame as `peer_df`, which is exactly what it would fall back to. Used only when the
    case carries its own step/amount/accounts and the index provably covers this past frame;
    otherwise the plain call runs.
    """
    from src.agents import investigator_agent as IA
    from src.reviewer import review_case
    from src.reviewer.reviewer import _as_case_dict

    def _fast_inputs(case: Any, past: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        cd = _as_case_dict(case)
        tx = next((cd[k] for k in ("current_txn", "transaction", "transaction_summary")
                   if isinstance(cd.get(k), Mapping) and all(x in cd[k] for x in ("step", "amount", "nameOrig", "nameDest"))), None)
        if tx is None or len(IA._INDEX_CACHE) != 1:
            return None
        ref, idx = next(iter(IA._INDEX_CACHE.values()))
        full = ref()
        step = int(tx["step"])
        if full is None or len(past) != int((idx.step < step).sum()) or (len(past) and int(past["step"].max()) >= step):
            return None
        own = full.iloc[idx.rows([str(tx["nameOrig"])], step, as_dest=False)]
        # cold-start peer percentile: the reviewer keeps only past rows of the same type when there
        # are any, so handing it exactly those rows gives the same percentile without a 6M-row filter
        ttype = str(tx.get("type", "") or "")
        peers = past
        if ttype and "type" in full.columns:
            masks = idx.__dict__.setdefault("_type_masks", {})  # lives and dies with this history's index
            if ttype not in masks:
                masks[ttype] = full["type"].to_numpy() == ttype
            pos = np.flatnonzero(masks[ttype] & (idx.step < step))
            if pos.size:
                peers = full.iloc[pos][["step", "type", "amount"]]
        return own, peers

    # The investigator's case carries no amount/type and the pipeline passes only EARLIER rows, so
    # the reviewer could never find the transaction itself and scored every case as amount 0.0 /
    # type TRANSFER. Its interface takes the real transaction as `current_txn`; supply it here.
    txns: dict[str, dict[str, Any]] = {}
    if candidates is not None:
        for r in candidates[["txn_id", "step", "type", "amount", "nameOrig", "nameDest"]].itertuples(index=False):
            txns[str(r.txn_id)] = {"txn_id": str(r.txn_id), "step": int(r.step), "type": str(r.type), "amount": float(r.amount),
                                   "nameOrig": str(r.nameOrig), "nameDest": str(r.nameDest)}

    def _review(case: Any, past_history_df: pd.DataFrame) -> Any:
        if txns:
            cd = _as_case_dict(case)
            tid = (cd.get("transaction_ids") or [None])[0]
            if str(tid) in txns:
                case = {**cd, "current_txn": txns[str(tid)]}
        fast = _fast_inputs(case, past_history_df) if len(past_history_df) >= IA._INDEX_MIN_ROWS else None
        if fast is None:
            return review_case(case, past_history_df, llm_client=client)
        own, peers = fast
        return review_case(case, own, peer_df=peers, llm_client=client)

    return _review


def seed_memory(memory: VerifiedMemory, seed_cands: pd.DataFrame, history: pd.DataFrame, client: Any) -> dict[str, Any]:
    labels = dict(zip(seed_cands["txn_id"].astype(str), seed_cands["isFraud"].astype(int)))
    memory.register_candidates(seed_cands)
    t0 = time.perf_counter()
    run_pipeline(
        seed_cands.drop(columns=["isFraud"]), history, setup="D", llm_client=client, reviewer_fn=reviewer_with(client, seed_cands),
        memory_writer=memory.ingest_pipeline_record, confirmation_labels=make_oracle(labels), out_dir=None,
    )
    memory.frozen = True
    return {"seed_cases": len(seed_cands), "seconds": round(time.perf_counter() - t0, 2), **memory.counts()}


def predictions_from_records(
    records: list[dict[str, Any]], txn_ids: pd.Series, setup: str, cfg: HarnessConfig
) -> tuple[np.ndarray, np.ndarray]:
    pred = pd.Series(0, index=txn_ids.astype(str).values, dtype=int)
    score = pd.Series(0.0, index=txn_ids.astype(str).values, dtype=float)
    for r in records:
        tid = str(r["txn_id"])
        if tid not in pred.index:
            continue
        conf = float((r.get("case") or {}).get("confidence", 0.0) or 0.0)
        status = r.get("status")
        if setup == "B":
            alert = conf >= cfg.b_alert_threshold
        else:
            alert = status == "APPROVED_FOR_ALERT" or (cfg.escalate_counts_as_alert and status == "ESCALATED")
        pred[tid] = int(alert)
        score[tid] = 0.5 * float(alert) + 0.5 * conf
    return pred.to_numpy(), score.to_numpy()


def _jsonable(obj: Any) -> Any:
    """Records hold dataclasses/enums (e.g. reviewer EvidenceRequest): make them plain JSON."""
    import dataclasses
    import enum

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_cases(out: Path, setup: str, records: list[dict[str, Any]]) -> Path:
    """Run-0 case records per setup, for the dashboard (reports/results/cases/setup_<X>.json)."""
    path = Path(out) / "cases" / f"setup_{setup}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(records), indent=1), encoding="utf-8")
    return path


def _logged_modes(log_path: Path) -> set[str]:
    """Which LLM tier actually answered (e.g. 'deterministic_stub' means no real model ran)."""
    modes: set[str] = set()
    if Path(log_path).exists():
        for line in Path(log_path).read_text(encoding="utf-8").splitlines():
            try:
                modes.add(str(json.loads(line).get("mode")))
            except json.JSONDecodeError:
                continue
    return modes


def record_fingerprint(r: Mapping[str, Any]) -> str:
    case = r.get("case") or {}
    key = json.dumps(
        [r.get("txn_id"), r.get("status"), r.get("reviewer_verdict"), case.get("claim"),
         round(float(case.get("confidence") or 0), 6), case.get("evidence_for"), case.get("evidence_against")],
        sort_keys=True, default=str,
    )
    return hashlib.sha256(key.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def _subsets(eval_df: pd.DataFrame, meta: pd.DataFrame | None, held_out: str) -> dict[str, np.ndarray]:
    ids = eval_df["txn_id"].astype(str)
    subsets = {"all": np.ones(len(ids), dtype=bool)}
    if meta is None:
        return subsets
    m = meta.assign(txn_id=meta["txn_id"].astype(str))
    held = set(m.loc[(m["pattern_name"] == held_out) & (m["isFraud"] == 1), "txn_id"])
    seen = set(m.loc[(m["pattern_name"] != held_out) & (m["isFraud"] == 1), "txn_id"])
    look = set(m.loc[m["is_lookalike"].astype(bool), "txn_id"])
    subsets["held_out_pattern_fraud"] = ids.isin(held).to_numpy()
    subsets["seen_pattern_fraud"] = ids.isin(seen).to_numpy()
    subsets["lookalike_legit"] = ids.isin(look).to_numpy()
    return subsets


def run_evaluation(cfg: HarnessConfig, inputs: HarnessInputs | None = None) -> dict[str, Any]:
    inputs = inputs or load_inputs(cfg)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)

    eval_df = inputs.eval_df.reset_index(drop=True)
    txn_ids = eval_df["txn_id"].astype(str)
    y = eval_df["isFraud"].astype(int).to_numpy()
    labels = dict(zip(txn_ids, y))
    oracle = make_oracle(labels)
    cands = inputs.candidates.copy()
    if cfg.max_k is not None:
        cands = cands.head(cfg.max_k)
    cands_nolabel = cands.drop(columns=["isFraud"], errors="ignore")
    held_ids = set()
    if inputs.scenario_meta is not None:
        meta = inputs.scenario_meta
        held_ids = set(meta.loc[meta["pattern_name"] == cfg.held_out_pattern, "txn_id"].astype(str))
    subsets = _subsets(eval_df, inputs.scenario_meta, cfg.held_out_pattern)
    in_topk = txn_ids.isin(set(cands["txn_id"].astype(str))).to_numpy()
    missed_below_k = int(((y == 1) & ~in_topk).sum())  # fraud the ranking never sent to the agents

    run_rows: list[dict[str, Any]] = []
    preds_run0: dict[str, np.ndarray] = {}
    scores_run0: dict[str, np.ndarray] = {}
    timings: list[dict[str, Any]] = []
    memory_seed_info: list[dict[str, Any]] = []
    llm_modes: set[str] = set()
    expl_rows: list[dict[str, Any]] = []

    def add_rows(setup: str, run: int, pred: np.ndarray, score: np.ndarray, extra: dict[str, Any] | None = None) -> None:
        for name, mask in subsets.items():
            if not mask.any():
                continue
            m = detection_metrics(y[mask], pred[mask], score[mask], ks=cfg.ks if name == "all" else ())
            m["missed_fraud_below_k"] = float(((y == 1) & ~in_topk & mask).sum())
            run_rows.append({"setup": setup, "run": run, "subset": name, **m, **(extra or {})})
        if run == 0:
            preds_run0[setup], scores_run0[setup] = pred, score

    # ---- Setup A (deterministic, one run)
    a_pred = eval_df["setup_a_pred"].astype(int).to_numpy()
    a_score = eval_df["setup_a_gb_prob"].astype(float).to_numpy()
    for run in range(cfg.n_runs):
        add_rows("A", run, a_pred, a_score)

    replay: dict[str, Any] = {}
    budget_clients: list[BudgetedClient] = []
    sequential_rows: list[dict[str, Any]] = []
    for run in range(cfg.n_runs):
        seed = cfg.base_seed + run
        client = BudgetedClient(LLMClient(LLMConfig(seed=seed, log_path=out / "logs" / f"llm_calls_run{run}.jsonl")), cfg.call_budget)
        budget_clients.append(client)

        def timed(label: str, **kw) -> list[dict[str, Any]]:
            t0 = time.perf_counter()
            client.scope = label
            if kw.get("setup") in ("C", "D"):
                kw.setdefault("reviewer_fn", reviewer_with(client, inputs.candidates))
            res = run_pipeline(cands_nolabel, inputs.history, llm_client=client, confirmation_labels=oracle, out_dir=None, **kw)
            secs = time.perf_counter() - t0
            timings.append({"setup": label, "run": run, "seconds": round(secs, 3), "cases": len(res.records),
                            "cases_per_minute": round(60.0 * len(res.records) / secs, 2) if secs else None})
            return res.records

        for setup in ("B", "C"):
            recs = timed(setup, setup=setup)
            p, s = predictions_from_records(recs, txn_ids, setup, cfg)
            add_rows(setup, run, p, s, review_dismissal(recs, labels) if setup == "C" else None)
            if run == 0:
                save_cases(out, setup, recs)
            expl_rows.append({"setup": setup, "run": run, **explanation_quality(recs)})

        recs = timed("D_memory_off", setup="D")
        p, s = predictions_from_records(recs, txn_ids, "D", cfg)
        add_rows("D_memory_off", run, p, s, review_dismissal(recs, labels))
        if run == 0:
            save_cases(out, "D_memory_off", recs)
        expl_rows.append({"setup": "D_memory_off", "run": run, **explanation_quality(recs)})

        memory = make_memory(cfg, f"run{run}", held_ids)
        memory.register_candidates(cands)
        client.scope = "memory_seed"
        memory_seed_info.append({"run": run, **seed_memory(memory, inputs.seed_candidates, inputs.history, client),
                                 "run_tag": f"run{run}", "database": str(memory.engine.url),
                                 "embedder": memory.embedder.name, "chain": getattr(memory.chain, "name", type(memory.chain).__name__),
                                 "chain_verifier": getattr(memory.chain, "identity", None),
                                 "chain_file": str(getattr(memory.chain, "path", "") or "") or None})
        hooks = memory.pipeline_hooks()
        hooks["memory_writer"] = None  # frozen: the main test never writes
        retrieval_log = RetrievalLog(hooks["memory_retriever"])
        hooks["memory_retriever"] = retrieval_log
        recs_d = timed("D", setup="D", **hooks)
        expl_rows.append({"setup": "D", "run": run, **explanation_quality(recs_d, retrieval_log)})
        p, s = predictions_from_records(recs_d, txn_ids, "D", cfg)
        used = sum(1 for r in recs_d if (r.get("case") or {}).get("memory_hints"))
        add_rows("D", run, p, s, {"cases_with_memory_hints": used, **review_dismissal(recs_d, labels)})
        if run == 0:
            save_cases(out, "D", recs_d)
        llm_modes.update(_logged_modes(client.config.log_path))

        if run == 0 and cfg.replay_check:
            replay_client = BudgetedClient(LLMClient(LLMConfig(seed=seed, log_path=out / "logs" / "llm_calls_replay.jsonl")), cfg.call_budget)
            replay_client.scope = "D_replay"
            recs_replay = run_pipeline(cands_nolabel, inputs.history, setup="D", llm_client=replay_client, reviewer_fn=reviewer_with(replay_client, inputs.candidates),
                                       confirmation_labels=oracle, out_dir=None, **hooks).records
            fa = [record_fingerprint(r) for r in recs_d]
            fb = [record_fingerprint(r) for r in recs_replay]
            same = sum(a == b for a, b in zip(fa, fb))
            replay = {"setup": "D", "seed": seed, "cases": len(fa), "identical_cases": same,
                      "replay_consistency": same / len(fa) if fa else float("nan")}

        if cfg.sequential_experiment:
            seq_mem = make_memory(cfg, f"run{run}_sequential", held_ids)
            seq_mem.register_candidates(cands)
            seed_memory(seq_mem, inputs.seed_candidates, inputs.history, client)
            seq_mem.frozen = False
            client.scope = "D_sequential"
            recs_seq = run_pipeline(cands_nolabel.sort_values("step"), inputs.history, setup="D", llm_client=client, reviewer_fn=reviewer_with(client, inputs.candidates),
                                    confirmation_labels=oracle, out_dir=None, **seq_mem.pipeline_hooks()).records
            p, s = predictions_from_records(recs_seq, txn_ids, "D", cfg)
            for name, mask in subsets.items():
                if mask.any():
                    sequential_rows.append({"setup": "D_sequential", "run": run, "subset": name,
                                            **detection_metrics(y[mask], p[mask], s[mask], ks=())})

    runs_df = pd.DataFrame(run_rows)
    runs_df.to_csv(out / "metrics_by_run.csv", index=False)

    summary_rows = []
    for (setup, subset), grp in runs_df.groupby(["setup", "subset"], sort=False):
        metric_cols = [c for c in grp.columns if c not in {"setup", "run", "subset"}]
        summ = summarize_runs(grp[metric_cols].to_dict("records"))
        row = {"setup": setup, "subset": subset}
        for k, v in summ.items():
            row[f"{k}_mean"], row[f"{k}_std"] = v["mean"], v["std"]
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out / "metrics_summary.csv", index=False)

    expl_df = pd.DataFrame(expl_rows)
    expl_df.to_csv(out / "explanation_quality.csv", index=False)
    expl_summary = {}
    for setup, grp in expl_df.groupby("setup", sort=False):
        cols = [c for c in grp.columns if c.startswith("expl_")]
        expl_summary[setup] = {c: {"mean": float(grp[c].mean()), "std": float(grp[c].std(ddof=0))} for c in cols}

    # ---- statistical checks on run 0
    pairs = [("A", "B"), ("B", "C"), ("C", "D"), ("D_memory_off", "D")]
    stats = {}
    for a, b in pairs:
        if a in preds_run0 and b in preds_run0:
            stats[f"{a}_vs_{b}"] = {
                "bootstrap_f1": paired_bootstrap(y, preds_run0[a], preds_run0[b], "f1", cfg.n_bootstrap),
                "mcnemar": mcnemar(y, preds_run0[a], preds_run0[b]),
            }

    # ---- false alarms at equal recall (run 0): Setup A's recall, and the best recall every setup can reach
    equal_recall: dict[str, Any] = {}
    if scores_run0:
        a_recall = float(((preds_run0.get("A", np.zeros_like(y)) == 1) & (y == 1)).sum() / max(1, y.sum()))
        reach = {k: float(((v > 0) & (y == 1)).sum() / max(1, y.sum())) for k, v in scores_run0.items()}
        common = min(reach.values()) if reach else float("nan")
        for name, target in (("at_setup_A_recall", a_recall), ("at_common_reachable_recall", common)):
            equal_recall[name] = {"target_recall": round(target, 4),
                                  **{k: false_alarms_at_recall(y, v, target) for k, v in scores_run0.items()}}

    # ---- LLM call budget actually used, per setup (summed over runs)
    budget_use: dict[str, dict[str, float]] = {}
    for bc in budget_clients:
        for scope, st in bc.stats().items():
            agg = budget_use.setdefault(scope, {"cases": 0.0, "calls": 0.0, "max_calls_per_case": 0.0, "cases_hitting_budget": 0.0,
                                                "blocked_calls": 0.0, "budget": st["budget"]})
            agg["cases"] += st["cases"]
            agg["calls"] += st["mean_calls_per_case"] * st["cases"]
            agg["max_calls_per_case"] = max(agg["max_calls_per_case"], st["max_calls_per_case"])
            agg["cases_hitting_budget"] += st["cases_hitting_budget"]
            agg["blocked_calls"] += st["blocked_calls"]
    for agg in budget_use.values():
        agg["mean_calls_per_case"] = round(agg.pop("calls") / agg["cases"], 3) if agg["cases"] else 0.0

    # ---- comparison with a dated prior run under matched conditions
    comparison_rows = None
    if cfg.compare_to is not None and (Path(cfg.compare_to) / "metrics_summary.csv").exists():
        prior_dir = Path(cfg.compare_to)
        prior_summary = json.loads((prior_dir / "evaluation_summary.json").read_text(encoding="utf-8")) if (prior_dir / "evaluation_summary.json").exists() else {}
        comp = compare_with_prior(summary_df, pd.read_csv(prior_dir / "metrics_summary.csv"),
                                  ["precision", "recall", "f1", "pr_auc", "false_alarms_per_1000_legit", "alerts_per_confirmed_fraud", "fraud_dismissal_rate"])
        comp.to_csv(out / "comparison_with_prior.csv", index=False)
        comparison_rows = {"prior_run": str(prior_dir), "prior_date": prior_summary.get("run_date"),
                           "prior_llm_modes": prior_summary.get("llm_modes"), "rows": len(comp)}

    result = {
        "run_date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_tag": cfg.run_tag,
        "equal_recall": equal_recall,
        "llm_call_budget": budget_use,
        "comparison_with_prior": comparison_rows,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
        "llm_modes": sorted(llm_modes),
        "n_eval": int(len(y)),
        "n_fraud": int(y.sum()),
        "n_candidates": int(len(cands)),
        "missed_fraud_below_k": missed_below_k,
        "memory_seed": memory_seed_info,
        "replay": replay,
        "timings": timings,
        "stats": stats,
        "explanation_quality": expl_summary,
    }
    if sequential_rows:
        pd.DataFrame(sequential_rows).to_csv(out / "sequential_update_experiment.csv", index=False)
        result["sequential_update_experiment"] = "reported separately in sequential_update_experiment.csv"
    (out / "evaluation_summary.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    from src.evaluation.report import write_report

    write_report(out, summary_df, runs_df, result, y, scores_run0)
    return result


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-runs", type=int, default=3)
    p.add_argument("--split", choices=["val", "test"], default="test",
                   help="val: tune settings; test: the one final run with frozen settings")
    p.add_argument("--max-k", type=int, default=None)
    p.add_argument("--chain", choices=["memory", "web3"], default="memory")
    p.add_argument("--chain-network", default="localhost")
    p.add_argument("--embedder", choices=["minilm", "hashing"], default="minilm")
    p.add_argument("--database-url", default=None)
    p.add_argument("--held-out-pattern", default="account_chain")
    p.add_argument("--seed-n-fraud", type=int, default=200)
    p.add_argument("--seed-n-legit", type=int, default=400)
    p.add_argument("--sequential", action="store_true", help="also run the sequential-update experiment")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument("--call-budget", type=int, default=5, help="LLM calls per case (0 = unlimited)")
    p.add_argument("--compare-to", type=Path, default=None, help="prior run folder to compare against")
    p.add_argument("--tag", default="run", help="short label stored with the run")
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "results")
    return p.parse_args()


def main() -> None:
    from src.orchestrator.llm_client import load_dotenv
    load_dotenv()  # FRAUDSCOPE_LLM_* from the gitignored .env, if present
    a = _parse_args()
    cfg = HarnessConfig(
        n_runs=a.n_runs, split=a.split, max_k=a.max_k, chain=a.chain, chain_network=a.chain_network, embedder=a.embedder,
        database_url=a.database_url, held_out_pattern=a.held_out_pattern, seed_n_fraud=a.seed_n_fraud,
        seed_n_legit=a.seed_n_legit, sequential_experiment=a.sequential, replay_check=not a.no_replay, out_dir=a.out_dir,
        call_budget=a.call_budget, compare_to=a.compare_to, run_tag=a.tag,
    )
    res = run_evaluation(cfg)
    print(json.dumps({k: res[k] for k in ("n_eval", "n_fraud", "n_candidates", "replay", "llm_modes")}, indent=2, default=str))
    print(f"Results written to {cfg.out_dir}")


if __name__ == "__main__":
    main()
