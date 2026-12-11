# Verified Memory, Blockchain Layer and Evaluation Harness

Owner: Jana. This guide covers what was built, how it follows the *Memory / Blockchain implementation brief*, how teammates plug into it, and how to run everything.

## 1. What is where

| Path | What it is |
|---|---|
| `src/memory/schemas.py` | `CaseEpisode`: the versioned case record (brief §01), the validator, and `episode_from_pipeline_record()` that converts Rina's pipeline record into an episode. |
| `src/memory/serialization.py` | Stable serialization and SHA-256 commitment. Uses a private nonce and evidence-file hashes. The opaque record ID is HMAC(org key, case ID). |
| `src/memory/db.py` | SQLAlchemy models. **SQLite + sqlite-vec is what runs** (no Docker on this machine, see §7); the PostgreSQL + pgvector path is kept, unused. Tables: `memory_cases`, `case_accounts`, `account_links`, `analyst_queue`, `integrity_alerts`, plus the `memory_vectors` vec0 index on SQLite. |
| `src/memory/embeddings.py` | sentence-transformers `all-MiniLM-L6-v2` (default). There is also a deterministic hashing embedder for tests. |
| `src/memory/policy.py` | Write rule, eligibility gate, and score components (45/20/15/20). |
| `src/memory/store.py` | `VerifiedMemory`: submit → anchor → eligible, plus corrections, analyst queue, hybrid retrieval, integrity check, and the pipeline hooks. |
| `src/chain/backend.py` | Chain interface, plus `InMemoryChain`, a pure-Python mirror of the contract rules for tests and fast sweeps. |
| `src/chain/client.py` | `Web3Chain`: the real contract via web3.py (Hardhat or Besu). |
| `contracts/` | Hardhat project: `FraudMemoryRegistry.sol` (OpenZeppelin AccessControl), contract tests, deploy script. |
| `besu/` | Four-validator QBFT network. `setup_network.py` (keys, genesis, per-node config), `start_network.ps1` / `stop_network.ps1` (native, no Docker). `docker-compose.yml` kept for later, unused. |
| `docker-compose.yml` | PostgreSQL 17 + pgvector (kept for the team, unused on this machine). |
| `alembic.ini`, `migrations/` | Schema migrations: `0001` tables, `0002` sqlite-vec index (SQLite only). |
| `src/evaluation/` | `harness.py` (Setups A–D, memory test, repeats, replay), `metrics.py` (incl. the explanation-quality rubric), `integrity_eval.py` (tamper, write-path and overhead tests), `report.py` (tables and charts). |
| `tests/test_memory.py`, `tests/test_harness.py` | pytest suites. `tests/test_chain_outage.py` is the opt-in node-outage test on Besu. Contract tests are in `contracts/test/`. |
| `docs/JANA_TEAM_REQUESTS.md` | What each teammate must run before the PaySim results can be produced. |

## 2. How it follows the brief

**Episode contents (§01).** A record has:
- case and transaction IDs
- accounts with roles
- sender→recipient links, shared entities and chain paths
- event, investigation and confirmation steps, plus derived UTC times
- pattern summary
- evidence for and against
- inspections, decisions (with actor, reason and round) and actions (with actor and time)
- confirmation source, verifier and confidence
- evidence references with SHA-256 hashes
- schema, model and prompt versions
- `prior_version` and `correction_reason`

**Confirmed only (§02).**
- `prior_suspicion`, `reviewer_verdict` and `final_outcome` are separate fields.
- Only `final_outcome ∈ {fraud, legitimate}` from an approved source and authorized verifier can be written.
- Reviewer approval and LLM confidence never confirm a case.
- Unconfirmed pipeline records go to `analyst_queue`.
- Corrections (`VerifiedMemory.correct`) append version N+1 linked to version N. Version N is kept and still verifies.

**Retrieve by meaning AND connections (§03).** Two candidate sets are built, then merged, deduplicated and ranked:
- *Semantic:* cosine distance in SQL: sqlite-vec (`memory_vectors`, vec0) on SQLite, pgvector on Postgres. numpy is the fallback if sqlite-vec cannot load. The vec query over-fetches (4 × limit) because the eligibility filters run after the vector search.
- *Links:* a recursive SQL CTE over `account_links` ⋈ `case_accounts` (up to 2 hops, only edges before the cutoff). No graph database is needed.

**Eligibility first, scoring second (§04).**
- The gate checks:
  - an authorized requester
  - a confirmed outcome
  - an approved source and verifier
  - the current eligible version
  - event and confirmation both before the investigation cutoff
  - not the held-out pattern or transaction
  - the per-row hash re-check against the chain
- If the chain is unavailable, the case is pending and not returned. If the hash fails, it is quarantined and an alert is logged.
- Score = 0.45·relevance + 0.20·importance + 0.15·recency + 0.20·quality. Each part is in [0, 1].
  - relevance = max(0.6·semantic + 0.4·link, link); cases below relevance 0.30 are not returned (so unrelated cases are never shown as "similar")
  - recency has a one-week half-life
- Retrieval returns 5 cases with IDs, outcome, dates, evidence, the score breakdown and the reasons.
- Memory is seeded from confirmed **training-period** cases and **frozen** for the main test. The sequential-update experiment is a separate, optional table.

**Blockchain as a shared receipt (brief p.2).**
- *On chain:* only the opaque record ID, version, SHA-256 commitment, prior-version link and commitment, correction-reason hash, verifier and timestamp. No customer data or evidence text.
- *Write:* validate → serialize → hash → row `pending_anchor` → verifier submits → receipt **and** event checked → `eligible`. `retry_pending()` re-reads chain state before resubmitting, so a lost receipt never double-submits.
- *Read:* retrieval ranks the eligible cases first, then re-checks each hash against the chain in rank order until 5 have passed. Nothing is returned without a passing check.
- *Reconcile:* `integrity_check()` compares the chain's `EntrySubmitted` events from **our own verifier** against storage, which finds deleted rows. On a shared chain, other organizations' records are not ours to reconcile. Experiments that run several stores on one contract give each store its own freshly authorized verifier key (`Web3Chain.with_fresh_verifier`). A hash cannot restore deleted data, so keep backups.
- *Contract:*
  - OpenZeppelin `AccessControl` with `VERIFIER_ROLE`
  - rejects unconfirmed attestations, empty values, duplicate versions, broken version links, and corrections without a reason
  - exposes `submitEntry`, `getEntry`, `verify`, `latestVersion`, `recordCount`/`recordIdAt` and the `EntrySubmitted` event

### Current results (100 demo cases, SQLite + sqlite-vec)

| | Local Hardhat node (`reports/results/INTEGRITY.md`) | Native Besu QBFT, 4 validators (`reports/results/INTEGRITY_besu.md`) |
|---|---|---|
| Tampering detected (7 types) | 100% each, 0 false alarms | 100% each, 0 false alarms |
| Write-path checks | 8 / 8 | 8 / 8 |
| Write overhead per case | +30.6 ms (2.4 → 33.0) | +1,997 ms (2.4 → 1,999.7; one block per write) |
| Retrieval overhead per query | +76.2 ms (5.6 → 81.8) | +20.1 ms (5.8 → 25.9) |
| Full integrity sweep (100 cases) | 2.5 s | 0.9 s |

The tampering types are: edited amount, edited evidence text, flipped outcome, an insider recomputing the stored
hash, swapped records, deleted rows, and forged unanchored rows. Besu writes are slower because each one waits for a
block (2 s block period). Besu reads are faster than Hardhat's because Besu answers `eth_call` faster than the
JavaScript Hardhat node; reads involve no transactions.

## 3. Interfaces for teammates

**Rina (orchestrator).** Setup D needs no changes to `pipeline.py`:

```python
from src.chain import InMemoryChain                  # or: from src.chain.client import Web3Chain
from src.memory import VerifiedMemory, MemoryPolicy

memory = VerifiedMemory(chain=Web3Chain(), policy=MemoryPolicy(excluded_patterns={"account_chain"}))
memory.register_candidates(candidates_df)            # gives the writer amount/type per txn
result = run_pipeline(candidates_df, history_df, setup="D",
                      confirmation_labels=oracle, **memory.pipeline_hooks())
```

The hooks are `memory_retriever(payload) -> list[dict]`, `memory_writer(record)` and `integrity_checker() -> bool`. Each retrieved case carries `final_label` (1/0), which `llm_client.py` already reads.

**Freedy (reviewer).** Verdicts are stored as `reviewer_verdict` and in `decisions`. They are never treated as the outcome.

**Ziad.** The harness reads `outputs/anomaly/test_anomaly_scores.parquet` (`setup_a_pred`, `setup_a_gb_prob`) and `data/processed/{train,val,test}_raw_clean.parquet`.

**Youssef.** The held-out pattern is `account_chain`, read from `data/processed/synthetic_scenarios_meta.parquet` (`pattern_name`). It is excluded on write and on read, and reported separately.

## 4. Running it (no Docker)

Install:

```powershell
pip install -r requirements-memory.txt
cd contracts; npm install; cd ..
```

`requirements-memory.txt` includes `sqlite-vec`. Nothing else is needed for the memory store. The database is the SQLite file
`outputs/memory/fraudscope_memory.db` (override with `FRAUDSCOPE_DATABASE_URL`). sqlite-vec is loaded on every
connection, and `memory_vectors` is created and backfilled automatically. To build the schema with migrations instead:

```powershell
python -m alembic upgrade head
```

Tests:

```powershell
python -m pytest -q tests
```

```powershell
cd contracts; npx hardhat test; cd ..
```

To force the numpy fallback (for comparison), set `$env:FRAUDSCOPE_DISABLE_SQLITE_VEC = "1"`.

### Local Hardhat chain (two terminals)

```powershell
cd contracts; npx hardhat node
```

```powershell
cd contracts; npx hardhat run scripts/deploy.js --network localhost; cd ..
python -m src.evaluation.integrity_eval --chain web3 --n-cases 100
```

### Besu QBFT, four validators, natively on Windows

One-time: put the portable tools in `besu/tools/` (gitignored):
- `besu-24.10.0.zip` from github.com/hyperledger/besu/releases (SHA-256 `2c3833aa…c601`)
- Eclipse Temurin 21 JRE zip `OpenJDK21U-jre_x64_windows_hotspot_21.0.13.1_2.zip` from adoptium.net (SHA-256 `e15ee1e5…c6c1`)

Unzip both so that `besu/tools/besu-24.10.0/` and `besu/tools/jdk-21*/` exist. No installer or admin rights are needed.
The scripts set `JAVA_HOME` themselves, so the system Java 8 does not matter.

Stop any Hardhat node first, because validator1 uses port 8545.

```powershell
python besu/setup_network.py
powershell -ExecutionPolicy Bypass -File besu/start_network.ps1
```

That starts validator1–4 (RPC 8545–8548, P2P 30303–30306) and waits until blocks are produced. Logs are in
`besu/network/validatorN/besu.log`. Next, load the keys and deploy:

```powershell
Get-Content besu/network/accounts.env | ForEach-Object { $k,$v = $_ -split '=',2; Set-Item "env:$k" $v }
cd contracts; npx hardhat run scripts/deploy.js --network besu; cd ..
python -m src.evaluation.integrity_eval --chain web3 --network besu --n-cases 100
```

This writes `reports/results/INTEGRITY_besu.md`. With 100 cases the run takes about 27 minutes because of the block time.

Opt-in node-outage test: it stops validator1 during writes, then restarts it.

```powershell
$env:FRAUDSCOPE_OUTAGE_TEST = "besu"; python -m pytest -q tests/test_chain_outage.py -s
```

Stop the network. `-Reset` also wipes the chain data:

```powershell
powershell -ExecutionPolicy Bypass -File besu/stop_network.ps1
```

The genesis enables Shanghai and Cancun from block 0 (`besu/qbftConfigFile.json`). The contract is compiled for Cancun,
and without them deployment fails with `INVALID_OPERATION`.

### Full evaluation

This needs the team's outputs first (see `docs/JANA_TEAM_REQUESTS.md`): `Inspect_and_split.py` → `features.py` →
`anomaly_agent.py` → `pattern_agent.py --splits train val test` → `ranking.py`.

```powershell
python -m src.evaluation.harness --split val --n-runs 1          # tune on validation only
python -m src.evaluation.harness --split test --n-runs 3 --chain web3
```

Results go to `reports/results/`: `RESULTS.md`, `metrics_summary.csv`, `metrics_by_run.csv`,
`explanation_quality.csv`, `evaluation_summary.json`, and PNG charts.

## 5. How predictions are scored (agree with the team)

- **Setup B:** alert if case confidence ≥ 0.5.
- **Setups C and D:** alert if `APPROVED_FOR_ALERT`, or `ESCALATED` (an analyst looks at it).
- **Outside the top-K:** never an alert.
- **Ranking score for PR-AUC and precision@K:** 0.5·alert + 0.5·confidence.
- **Explanation quality:** each investigated case scores 0/1 on three things. *Grounded*: every number and memory
  claim it cites matches the case's own data. *Consistent*: the claim points the same way as its evidence and
  confidence. *Memory used correctly*: cited memory cases were really returned by the retriever for that transaction,
  passed the hash check and have a confirmed label; this one counts only cases that cite memory. The mean per setup
  goes in `RESULTS.md`. It measures traceability, not truth (`src/evaluation/metrics.py`).
- **Statistics:** each comparison (A→B, B→C, C→D, memory-off→D) gets a paired bootstrap on F1 and a McNemar test.

## 6. Limits to state in the report

- A matching hash proves consistency with an anchored version. It does not prove the evidence or the fraud conclusion is true.
- An altered record submitted *before* anchoring is not exposed by its hash.
- Four Besu processes on one laptop simulate four organizations; they are not four independent banks. Collusion and key compromise remain limits.
- Until the team plugs in a real LLM, every agent call is answered by the deterministic stub. Repeated-run variability is then zero, and `RESULTS.md` says so.
- `InMemoryChain` is a mirror of the contract rules for tests and fast sweeps, not a blockchain. Report blockchain numbers from `--chain web3`.

## 7. Deviation from the brief

**PostgreSQL + pgvector were replaced by SQLite + sqlite-vec, and the Besu containers by native Besu processes,
because Docker cannot run on the development machine.**

- **Unchanged:** the data model (same SQLAlchemy models and Alembic migrations), hybrid retrieval (semantic search in SQL plus a
  recursive `WITH RECURSIVE` account-link search), the eligibility gate, the 45/20/15/20 scoring rule, and every
  integrity check (on-write receipt and event check, on-read hash check, deletion reconciliation).
- **Vector search** still runs as an indexed query inside the database: a `vec0` virtual table with cosine distance
  over the same 384-dim vectors. A test shows sqlite-vec and the exact numpy computation return the same top-5,
  up to exact ties.
- **Besu** is the same four-validator QBFT network, started as four local processes by `besu/start_network.ps1`
  instead of `docker compose`. Keys and genesis are generated in Python, so setup needs neither Docker nor Java.
- **Kept for later:** the PostgreSQL code path, `docker-compose.yml`, `besu/docker-compose.yml`
  (`python besu/setup_network.py --docker`), and migration `0001`. Setting `FRAUDSCOPE_DATABASE_URL` to a
  PostgreSQL URL switches back to pgvector without code changes.
- **Limits of the replacement:** SQLite allows one writer at a time, which is fine for a single verifier process
  but not for several services writing at once. sqlite-vec (v0.1.9) is a younger extension than pgvector, and
  its index is a brute-force KNN rather than an approximate index such as HNSW. That is fine at thousands of cases;
  at millions it would be slower.
