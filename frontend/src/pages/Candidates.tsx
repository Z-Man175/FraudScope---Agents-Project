import { useState } from "react";
import { api, type Candidate, type InvestigateResult } from "../api";
import { Badge, Card, Empty, ErrorNote, Loading, Modal, Mono, PageHeader, ScoreBar, Tabs, fmt } from "../components/ui";
import { useApi, useDebounced } from "../hooks";
import { CaseBody } from "./CaseDetail";

const PAGE = 50;

function Investigate({ cand }: { cand: Candidate }) {
  const [setup, setSetup] = useState<"B" | "C" | "D">("D");
  const [res, setRes] = useState<InvestigateResult>();
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string>();
  const run = async () => {
    setBusy(true);
    setErr(undefined);
    setRes(undefined);
    try {
      setRes(await api.investigate(cand.txn_id, setup));
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <div className="toolbar">
        <Tabs
          label="Setup"
          value={setup}
          onChange={setSetup}
          options={[
            { value: "B", label: "B · investigator" },
            { value: "C", label: "C · + reviewer" },
            { value: "D", label: "D · + memory" },
          ]}
        />
        <button type="button" className="btn primary" onClick={run} disabled={busy}>
          {busy ? "Investigating…" : "Run agents now"}
        </button>
      </div>
      <ErrorNote error={err} />
      {busy && <Loading label="The agents are gathering evidence" />}
      {res && (
        <>
          <p className="note" data-tone={res.ground_truth === 1 ? undefined : "teal"} style={{ marginBottom: 16 }}>
            Finished in {res.seconds}s. Ground truth for this transaction: <b>{res.ground_truth === 1 ? "fraud" : "legitimate"}</b>.
            {!res.verified_against_chain && setup === "D" && " Memory hints were not re-checked against a chain here, so memory use is not scored."}
          </p>
          <CaseBody record={res.record} explanation={res.verified_against_chain ? res.explanation : { ...res.explanation, memory_ok: null }} />
        </>
      )}
    </>
  );
}

export default function Candidates() {
  const [split, setSplit] = useState<"test" | "val">("test");
  const [source, setSource] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const [open, setOpen] = useState<Candidate | null>(null);
  const dq = useDebounced(q);
  const { data, error, loading } = useApi(() => api.candidates({ split, q: dq, source, limit: PAGE, offset: page * PAGE }), [split, dq, source, page]);

  return (
    <>
      <PageHeader eyebrow="Investigate" title="Ranked candidates">
        <p>
          The top-K transactions that the anomaly agent (Setup A model) and the pattern agent pushed up. Only these are sent to
          the investigation agents. Open one to run the agents on it live.
        </p>
      </PageHeader>

      <Card>
        <div className="toolbar">
          <Tabs label="Split" value={split} onChange={(v) => { setSplit(v); setPage(0); }} options={[{ value: "test", label: "Test" }, { value: "val", label: "Validation" }]} />
          <Tabs
            label="Source"
            value={source}
            onChange={(v) => { setSource(v); setPage(0); }}
            options={[
              { value: "", label: "All" },
              { value: "anomaly", label: "Anomaly" },
              { value: "pattern", label: "Pattern" },
              { value: "both", label: "Both" },
            ]}
          />
          <span className="spacer" />
          <div className="search">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="M20 20l-4-4" />
            </svg>
            <input className="input" type="search" placeholder="Search txn, account, pattern…" aria-label="Search candidates" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
          </div>
        </div>
        <ErrorNote error={error} />
        {loading ? (
          <Loading />
        ) : !data?.rows.length ? (
          <Empty title="No candidates">Run the ranking stage, or clear the filters.</Empty>
        ) : (
          <>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th className="num">Rank</th>
                    <th>Transaction</th>
                    <th>Type</th>
                    <th className="num">Amount</th>
                    <th>From → To</th>
                    <th>Source</th>
                    <th>Score</th>
                    <th>Patterns</th>
                    <th>Truth</th>
                  </tr>
                </thead>
                <tbody>
                  {data.rows.map((c) => (
                    <tr key={c.txn_id} data-click onClick={() => setOpen(c)}>
                      <td className="num">{c.rank}</td>
                      <td>
                        <button type="button" className="row-link" style={{ background: "none", border: 0, padding: 0, cursor: "pointer" }} onClick={(e) => { e.stopPropagation(); setOpen(c); }}>
                          {c.txn_id}
                        </button>
                        <div className="subtle">step {c.step}</div>
                      </td>
                      <td>{c.type}</td>
                      <td className="num">{fmt.money(c.amount)}</td>
                      <td>
                        <Mono>{fmt.short(c.nameOrig, 8)}</Mono> → <Mono>{fmt.short(c.nameDest, 8)}</Mono>
                      </td>
                      <td>
                        <Badge>{c.source}</Badge>
                      </td>
                      <td>
                        <ScoreBar value={c.ranking_score} tone={c.ranking_score > 0.7 ? "rose" : "violet"} /> <span className="subtle">{fmt.num(c.ranking_score, 2)}</span>
                      </td>
                      <td>
                        <div className="chips">{c.pattern_types ? c.pattern_types.split(",").map((p) => <Badge key={p} tone="amber">{p}</Badge>) : <span className="subtle">–</span>}</div>
                      </td>
                      <td>{c.isFraud ? <Badge tone="rose">fraud</Badge> : <Badge tone="teal">legit</Badge>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="pager">
              <span>
                {fmt.int(page * PAGE + 1)}–{fmt.int(Math.min(data.total, (page + 1) * PAGE))} of {fmt.int(data.total)}
              </span>
              <span className="card-actions">
                <button type="button" className="btn small" disabled={page === 0} onClick={() => setPage(page - 1)}>
                  Previous
                </button>
                <button type="button" className="btn small" disabled={(page + 1) * PAGE >= data.total} onClick={() => setPage(page + 1)}>
                  Next
                </button>
              </span>
            </div>
          </>
        )}
      </Card>

      <Modal open={open !== null} onClose={() => setOpen(null)} title={open ? `Candidate ${open.txn_id}` : ""} wide>
        {open && (
          <>
            <dl className="kv" style={{ marginBottom: 18 }}>
              {(
                [
                  ["Amount", fmt.money(open.amount)],
                  ["Type", open.type],
                  ["Step", open.step],
                  ["Rank", open.rank],
                  ["Anomaly score", fmt.num(open.combined_anomaly_score)],
                  ["GB probability", fmt.num(open.setup_a_gb_prob)],
                  ["Pattern score", fmt.num(open.pattern_score)],
                  ["Ranking score", fmt.num(open.ranking_score)],
                ] as [string, string | number][]
              ).map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
            {open.pattern_reasons && <p className="muted">{open.pattern_reasons}</p>}
            <Investigate cand={open} />
          </>
        )}
      </Modal>
    </>
  );
}
