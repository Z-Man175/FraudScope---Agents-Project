import { useState } from "react";
import { api } from "../api";
import { Badge, Card, Empty, ErrorNote, Loading, PageHeader, ScoreBar, Tabs, fmt } from "../components/ui";
import { useApi, useDebounced } from "../hooks";
import { href, navigate } from "../router";

const PAGE = 50;
const SETUPS = [
  { value: "B", label: "B · investigator" },
  { value: "C", label: "C · + reviewer" },
  { value: "D_memory_off", label: "D · memory off" },
  { value: "D", label: "D · verified memory" },
];

export default function Cases({ initialSetup }: { initialSetup?: string }) {
  const [setup, setSetup] = useState(SETUPS.some((s) => s.value === initialSetup) ? initialSetup! : "D");
  const [status, setStatus] = useState("");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const dq = useDebounced(q);
  const { data, error, loading } = useApi(() => api.cases({ setup, status, q: dq, limit: PAGE, offset: page * PAGE }), [setup, status, dq, page]);
  const counts = data?.status_counts ?? {};
  const all = Object.values(counts).reduce((a, b) => a + b, 0);

  return (
    <>
      <PageHeader eyebrow="Investigate" title="Cases">
        <p>Every candidate the agents investigated, with the reviewer's decision. Compare the same transaction across setups B–D.</p>
      </PageHeader>
      <Card>
        <div className="toolbar">
          <Tabs label="Setup" value={setup} onChange={(v) => { setSetup(v); setPage(0); }} options={SETUPS} />
          <span className="spacer" />
          <div className="search">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="M20 20l-4-4" />
            </svg>
            <input className="input" type="search" placeholder="Search case, txn, pattern…" aria-label="Search cases" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
          </div>
        </div>
        <div className="toolbar">
          <Tabs
            label="Status"
            value={status}
            onChange={(v) => { setStatus(v); setPage(0); }}
            options={[{ value: "", label: "All", count: all }, ...Object.entries(counts).map(([k, n]) => ({ value: k, label: fmt.label(k).toLowerCase(), count: n }))]}
          />
        </div>
        <ErrorNote error={error} />
        {loading ? (
          <Loading />
        ) : !data?.rows.length ? (
          <Empty title="No cases">Run the evaluate stage to produce investigated cases.</Empty>
        ) : (
          <>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th className="num">Rank</th>
                    <th>Case</th>
                    <th className="num">Amount</th>
                    <th>Claim</th>
                    <th>Confidence</th>
                    <th>Status</th>
                    <th className="num">Rounds</th>
                    <th className="num">Memory</th>
                    <th>Truth</th>
                  </tr>
                </thead>
                <tbody>
                  {data.rows.map((r) => (
                    <tr key={r.case_id} data-click onClick={() => navigate(`cases/${setup}/${r.case_id}`)}>
                      <td className="num">{r.rank ?? "–"}</td>
                      <td>
                        <a className="row-link" href={href(`cases/${setup}/${r.case_id}`)} onClick={(e) => e.stopPropagation()}>
                          {r.case_id}
                        </a>
                        <div className="chips" style={{ marginTop: 4 }}>
                          {r.pattern_types ? r.pattern_types.split(",").map((p) => <Badge key={p} tone="amber">{p}</Badge>) : <span className="subtle">{r.type ?? ""}</span>}
                        </div>
                      </td>
                      <td className="num">{fmt.money(r.amount)}</td>
                      <td>
                        <Badge tone={r.claim === "likely_fraud" ? "rose" : r.claim === "likely_legitimate" ? "teal" : "amber"}>{r.claim}</Badge>
                      </td>
                      <td>
                        <ScoreBar value={r.confidence} tone={r.confidence > 0.7 ? "rose" : "violet"} /> <span className="subtle">{fmt.pct(r.confidence, 0)}</span>
                      </td>
                      <td>
                        <Badge>{r.status}</Badge>
                      </td>
                      <td className="num">{r.evidence_rounds_used}</td>
                      <td className="num">{r.memory_hints || <span className="subtle">–</span>}</td>
                      <td>{r.final_label == null ? <span className="subtle">–</span> : r.final_label ? <Badge tone="rose">fraud</Badge> : <Badge tone="teal">legit</Badge>}</td>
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
    </>
  );
}
