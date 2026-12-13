# FraudScope

**Transaction monitoring with agentic fraud investigation and verified, blockchain-anchored memory.**

An organisation uploads its transactions (or streams them in through an API). FraudScope checks them hour by
hour and reports which records look like fraud, when they happened, which accounts are involved, why the
agents think so, and how confident they are. Analysts confirm or dismiss each flag, and their decisions become
verified cases the agents consult next time.

FraudScope turns a stream of mobile-money transactions (PaySim) into a short list of explained alerts.
An anomaly agent and a pattern agent rank suspicious transactions. An investigation agent gathers evidence
on each top candidate, and a reviewer challenges its claim. A verified memory of past confirmed cases helps
both of them, and every memory record is anchored on a permissioned blockchain, so a quietly edited case is
detected before it can mislead an investigation.

The project compares four setups on the same test period:

| Setup | What runs |
|---|---|
| **A** | Anomaly baseline (gradient boosting + isolation forest) |
| **B** | A's candidates → investigation agent |
| **C** | B + reviewer (account baselines, veto rules, evidence rounds) |
| **D** | C + verified memory (and **D_memory_off**, the same system with memory disabled, to isolate its effect) |

## Team

| Member | Part |
|---|---|
| Ziad | Data preparation and chronological split, leak-free features, anomaly agent (Setup A), ranking |
| Youssef | Synthetic fraud and look-alike scenarios, pattern analysis agent, the held-out `account_chain` family |
| Rina | Investigation agent, LLM client, orchestrator (Setups B–D) |
| Freedy | Reviewer: account baselines, veto rules, LLM reviewer |
| Jana | Verified memory, blockchain integrity layer (Hardhat + Besu QBFT), evaluation harness |

## Repository layout

```
src/
  data/                   scenarios.py, Inspect_and_split.py, features.py      (Youssef, Ziad)
  agents/                 anomaly_agent.py, pattern_agent.py, ranking.py,
                          investigator_agent.py                                (Ziad, Youssef, Rina)
  reviewer/               reviewer module                                      (Freedy)
  orchestrator/           llm_client.py, pipeline.py                           (Rina)
  memory/                 verified memory store, policy, embeddings            (Jana)
  chain/                  in-process contract mirror + web3 client             (Jana)
  evaluation/             harness, metrics, integrity evaluation, reports      (Jana)
  pattern_agent_youssef/  Youssef's standalone pattern agent (see below)
  monitor/                live monitor: column mapping, scoring with the trained
                          models, hour-by-hour replay, live ingest, decisions
  api/                    FastAPI backend for the dashboard and the monitor API
  cli.py                  one command to run every stage
contracts/                FraudMemoryRegistry.sol (Hardhat project)
besu/                     4-validator QBFT network, runs natively (no Docker)
migrations/               Alembic migrations for the memory database
frontend/                 dashboard (Vite + React + TypeScript + plain CSS)
tests/                    pytest suite
docs/                     setup guide, status reports, team requests
reports/results/          evaluation and integrity results
```

`src/pattern_agent_youssef/` is Youssef's original, self-contained pattern agent with its own detectors,
ranking and test scripts. The integrated version used by the pipeline is `src/agents/pattern_agent.py`.
Both are kept: the standalone one documents the design (see its `PATTERNS.md`) and its scripts run as part
of the test suite.

## Setup

Requirements: Python 3.12, Node.js 22.12+ (or 20.19+), and for the Besu network a Java 21 runtime
(see `docs/JANA_SETUP.md`). Docker is not needed.

```powershell
pip install -r requirements.txt
cd contracts; npm install; cd ..
cd frontend; npm install; cd ..
python -m alembic upgrade head
```

### Data

Download the PaySim dataset (*Synthetic Financial Datasets For Fraud Detection* on Kaggle, a single CSV
of about 6.3 million rows) and save it as:

```
data/raw/paysim dataset.csv
```

The data folder is not committed.

## Running

### The whole pipeline

```powershell
python -m src.cli run
```

The stages run in order: `scenarios → split → features → anomaly → pattern → ranking → evaluate`. Useful options:

```powershell
python -m src.cli status                         # what has run, what is missing
python -m src.cli run --only evaluate            # one stage
python -m src.cli run --from pattern             # resume from a stage
python -m src.cli run --n-runs 3 --chain web3    # 3 seeds, memory anchored on a running chain
python -m src.cli run --with-integrity           # also run the tampering evaluation (needs a chain)
```

Logs go to `outputs/logs/pipeline.log`; results go to `reports/results/` (`RESULTS.md`, metrics CSVs, per-case JSON).

### The dashboard

```powershell
cd frontend; npm run build; cd ..
python -m src.cli serve
```

Open http://127.0.0.1:8000. The **Monitor** section is the product:

- **Upload data**: drop any transaction CSV, or replay the PaySim file on the server. PaySim and most bank
  exports are mapped automatically; otherwise pick the date/time (or hour step), amount, sender, receiver and,
  optionally, type and a known-fraud label. Following the team's cleaning, balance columns and the bank's own
  flag are dropped, rows are put in time order and every row gets a transaction id.
- **Live view**: the file is replayed one hour of data at a time with the data clock, hourly activity chart,
  counters and a live feed of flags. Pause, resume or stop at any time.
- **Flagged records**: every investigated transaction with when it happened and was flagged, the accounts,
  amount, verdict (fraud alert / needs review / cleared), the agents' confidence and reason. Filter, search
  and export to CSV. Each record opens the full investigation (evidence for and against, reviewer rounds,
  memory hints) with **Confirm fraud** / **Mark legitimate** buttons; decisions are written to the verified
  memory (a changed decision becomes a new version; the old one stays for the audit trail).
- **Data entry**: type a single transaction by hand (amount, type, sender, receiver, time) and get a
  verdict: fraud alert / needs review / looks legitimate, with the investigator's fraud confidence, the
  reasons, the score breakdown (gradient boosting probability, anomaly score against the validation period,
  pattern score, ranking score) and the full investigation. It can be compared with the earlier activity of
  the same accounts in a monitoring run, and "a known fraud" / "a normal transfer" fill the form with a real
  transaction from that run.
- **Live feed API**: open a feed and push transactions from your own system:

  ```powershell
  curl.exe -X POST http://127.0.0.1:8000/api/monitor/streams/<feed-id>/transactions -H "Content-Type: application/json" -d '{\"transactions\": [{\"timestamp\": \"2026-05-01T09:14:00\", \"type\": \"TRANSFER\", \"amount\": 181000, \"nameOrig\": \"C1305486145\", \"nameDest\": \"C553264065\"}]}'
  ```

How a transaction is judged: the monitor adds no detection logic of its own. It treats each hour of data
as one batch and runs the team's stages on it, with the models and settings the pipeline trained and chose:
Ziad's leak-free features and anomaly blend (`w * to_unit_rank(gb) + (1 - w) * to_unit_rank(iso)`),
Youssef's pattern detectors (an event becomes visible at the hour it completes), Ziad's `rank_candidates`
with the validated alpha, then the top transactions of the hour (the investigation budget) go to Rina's
investigator, Freedy's reviewer and Jana's verified memory (Setup D). Nothing from a later hour is used to
judge an earlier transaction, and live-pushed transactions get exactly the same model scores as the same
rows replayed from a file.

The monitor needs trained models, so run the pipeline once first. Its state lives in `outputs/monitor/`
(uploads, per-run results, memory database and a file-backed chain mirror). Set
`FRAUDSCOPE_MONITOR_CHAIN=web3` to anchor monitor memory on a running chain instead.

The **Research** and **Trust** sections show the offline study: pipeline status and live log, ranked
candidates (each can be investigated live), every case, pattern events, the verified memory, chain integrity
results and the A–D comparison.

For frontend development with hot reload, run `python -m src.cli serve` and, in a second terminal,
`cd frontend; npm run dev`, then open http://localhost:5173 (API calls are proxied to port 8000).

### The blockchain

Development chain (Hardhat):

```powershell
cd contracts; npx hardhat node
cd contracts; npx hardhat run scripts/deploy.js --network localhost
```

Four-validator Besu QBFT network, natively on Windows: see `docs/JANA_SETUP.md`.

## Tests

```powershell
python -m pytest -q tests
cd contracts; npx hardhat test
```

Some tests are opt-in: the web3 tests need a running Hardhat node, the node-outage tests need the Besu network
(`FRAUDSCOPE_OUTAGE_TEST=besu`), and the slowest pattern-agent script needs `FRAUDSCOPE_SLOW=1`.

## Further documentation

- `docs/JANA_SETUP.md`: memory, chain and evaluation setup in detail, with results
- `docs/JANA_TEAM_REQUESTS.md`: open requests between team members
- `src/pattern_agent_youssef/PATTERNS.md`: the fraud patterns and how they are detected
- `reports/results/`: the latest evaluation and integrity reports
