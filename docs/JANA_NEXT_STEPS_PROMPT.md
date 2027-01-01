# Prompt: finish Jana's part of FraudScope (no Docker)

Copy everything below the line into a new AI coding session opened in the FraudScope repo.

---

You are helping me (Jana) finish my part of FraudScope, a fraud-detection project for the
Designing Intelligent Agents course. My part is **verified memory**, the **blockchain integrity
layer** and the **evaluation harness**. Most of it is already built on the branch
`jana/memory-chain-eval`. Read `docs/JANA_SETUP.md` and `docs/Jana_Status_Report.pdf` first. They
describe what exists, how it is tested and what is missing.

## Hard rules

1. **Do not commit or push anything.** I commit manually.
2. **Never add yourself as an author or co-author** (no `Co-Authored-By` lines, no AI attribution).
3. **Docker cannot run on my machine.** Do not use Docker, docker-compose, PostgreSQL or pgvector
   for anything. Use the replacements below. Leave the existing PostgreSQL code path and the
   docker-compose files in place but unused, so the team can switch back later.
4. Don't change teammates' code (`src/agents/`, `src/orchestrator/`, the data scripts) unless I
   ask. If you need something from them, write it down as a request.
5. After every step, run `python -m pytest -q tests` and, for contract changes,
   `cd contracts; npx hardhat test`. Nothing that passes today may start failing.
6. Machine: Windows 11, Python 3.12, Node 22, Java 8 on PATH (too old for Besu), no admin
   rights assumed.

## Replacements for Docker / PostgreSQL / pgvector

| Original (brief) | Replacement | Why it is acceptable |
|---|---|---|
| PostgreSQL | **SQLite file database** (`outputs/memory/fraudscope_memory.db`) through the same SQLAlchemy models and Alembic migrations | Already supported as the fallback; serverless; still relational, still supports `WITH RECURSIVE` for account-link search |
| pgvector | **sqlite-vec** (`pip install sqlite-vec`, a vector-search extension for SQLite) | Real indexed vector search inside the database, cosine distance, 384-dim vectors. Tested on this machine: v0.1.9 loads and returns correct nearest neighbours |
| Besu QBFT in Docker | **Besu run natively**: Besu binary distribution + a portable **JDK 21** zip (Eclipse Temurin from adoptium.net, no installer, no admin) with 4 validator processes on localhost | Same QBFT network with 4 validators, just without containers |
| Docker Compose | **PowerShell start/stop scripts** (`besu/start_network.ps1`, `besu/stop_network.ps1`) | Same repeatable one-command setup |

If native Besu cannot be made to work on Windows after reasonable effort, stop and tell me. The
fallbacks are, in order: (a) Besu inside WSL2 (no Docker needed), (b) keep the local Hardhat node,
which already works, and record the missing QBFT demo as a limitation.

## Tasks, in order

### 1. Swap pgvector for sqlite-vec
- Add `sqlite-vec` to `requirements-memory.txt`.
- In `src/memory/db.py` `make_engine()`: on SQLite, load the extension on every connection
  (`dbapi_conn.enable_load_extension(True); sqlite_vec.load(dbapi_conn); enable_load_extension(False)`)
  in the existing `connect` event listener. If loading fails, log a warning and keep the current
  numpy fallback so tests still pass.
- Create a `vec0` virtual table, e.g. `memory_vectors(case_row_id INTEGER PRIMARY KEY,
  embedding float[384] distance_metric=cosine)`. Create it in the Alembic migration (new revision
  `0002_sqlite_vec`, SQLite only) and in `create_all` for tests. Note: the hashing embedder and
  MiniLM both produce 384-dim vectors; check the dimension against `embeddings.py`.
- Keep `memory_vectors` in sync in `store.py` everywhere a `MemoryCase` row with an embedding is
  inserted, corrected or deleted.
- In `VerifiedMemory._semantic_candidates()`: on SQLite with the extension loaded, query
  `memory_vectors` with `embedding MATCH ? AND k = ?`, join back to `memory_cases` and apply the
  existing filters (status eligible, is_latest, event_step < cutoff, same embedder). Over-fetch
  (e.g. k = limit × 4) because the filters run after the vector search. Similarity = 1 − distance.
  Keep the PostgreSQL branch and the numpy branch unchanged.
- Tests: a new test proving sqlite-vec and numpy return the same top-5 on the same data, plus a
  test that the vector table stays in sync after a correction.
- **Done when:** all tests pass, and the overhead numbers in `reports/results/INTEGRITY.md` are
  regenerated with sqlite-vec active.

### 2. Run the Besu QBFT network without Docker
- Use the Besu version already pinned in `besu/docker-compose.yml` (24.10.0) unless it fails on
  Windows. Unzip Besu and the JDK into `besu/tools/` (add it to `besu/.gitignore`). Ask me before
  downloading anything and tell me the file names, sources and sizes.
- Change `besu/setup_network.py` so that it still writes keys, genesis and `accounts.env`, but
  writes per-node data folders and launch arguments for **localhost** instead of the Docker subnet:
  RPC ports 8545-8548, P2P ports 30303-30306, node 1 as bootnode, `JAVA_HOME` pointing at the
  portable JDK.
- Add `besu/start_network.ps1` (start 4 nodes in the background, wait until blocks are produced)
  and `besu/stop_network.ps1`.
- Deploy with `npx hardhat run scripts/deploy.js --network besu` and run
  `python -m src.evaluation.integrity_eval --chain web3 --network besu`.
- **Done when:** 4 validators produce blocks, the contract deploys, and the tamper and write-path
  checks match the Hardhat results. Record Besu overhead numbers separately; they will be higher
  because of the ~2 s block time.

### 3. Pending-write test on a real chain
- Add an opt-in test that stops one Besu node (or the Hardhat node) during a write, checks the
  case stays `pending_anchor` and is never retrieved, restarts the node, runs `retry_pending()` and
  checks the case becomes eligible exactly once (no duplicate version on chain).

### 4. Explanation-quality metric
- The technical plan's evaluation slide lists explanation quality. Add a simple rubric in
  `src/evaluation/metrics.py`: for each investigated case score 0/1 on *grounded* (cites evidence
  that exists in the case), *consistent* (the verdict matches the cited evidence) and *uses
  memory correctly* (cited memory cases were actually retrieved and verified). Report the mean per
  setup. Make it work on the current stub output so it is ready when a real LLM arrives.

### 5. Real PaySim run (only when the team's outputs exist)
- Check that `data/` and the team's outputs exist. If they don't, stop and write me a short list
  of what each teammate must run first: `Inspect_and_split` → features → `anomaly_agent` →
  `pattern_agent --splits train val test` → ranking.
- If they exist: run the harness on the **validation** split to tune the scoring weights,
  `min_relevance`, the recency decay and the similarity floor (small grid search). Freeze the
  chosen values in a config file, then run once on the **test** split with `--n-runs 3`.
  Never tune on test data.

### 6. Real LLM (only when Rina has connected a model)
- Rerun step 5 with `--n-runs 5` and report mean ± standard deviation per setup.

### 7. Documentation
- Update `docs/JANA_SETUP.md`: new setup instructions without Docker, the sqlite-vec and native
  Besu commands, and a clearly labelled **"Deviation from the brief"** section. It should say
  PostgreSQL + pgvector were replaced by SQLite + sqlite-vec because Docker was unavailable, that
  the data model, hybrid retrieval, scoring rule and integrity checks are unchanged, and that the
  limits are single-writer concurrency and a younger vector extension.
- Regenerate `docs/Jana_Status_Report.pdf` with the new status.
- Finish with a short summary for me: what changed, what passed, what is still blocked and on
  whom. Remember: **do not commit**.
