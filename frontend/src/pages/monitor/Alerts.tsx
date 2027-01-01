import { useState } from "react";
import { api } from "../../api";
import { Badge, Card, Empty, ErrorNote, Loading, PageHeader, Tabs, fmt } from "../../components/ui";
import { useApi, useDebounced } from "../../hooks";
import { href, navigate } from "../../router";
import { Accounts, Confidence, VerdictBadge, when } from "./common";

const PAGE = 50;

export default function Alerts({ sid }: { sid: string }) {
  const [verdict, setVerdict] = useState("flagged");
  const [decided, setDecided] = useState("any");
  const [sort, setSort] = useState("recent");
  const [q, setQ] = useState("");
  const [page, setPage] = useState(0);
  const dq = useDebounced(q);
  const stream = useApi(() => api.monitor.stream(sid, 0), [sid], 5000);
  const { data, error, loading } = useApi(() => api.monitor.alerts(sid, { verdict, decided, sort, q: dq, limit: PAGE, offset: page * PAGE }), [sid, verdict, decided, sort, dq, page], 5000);
  const counts = data?.counts;
  const s = stream.data?.stream;

  return (
    <>
      <PageHeader eyebrow={s ? `Monitor / ${s.name}` : "Monitor"} title="Flagged records">
        <p>
          Every transaction the agents investigated in this run: when it happened, who sent and received it, why the agents think it is fraud and how sure they are. Open one to confirm or
          dismiss it.
        </p>
      </PageHeader>
      <Card>
        <div className="toolbar">
          <Tabs
            label="Verdict"
            value={verdict}
            onChange={(v) => { setVerdict(v); setPage(0); }}
            options={[
              { value: "flagged", label: "Flagged", count: counts ? counts.alert + counts.review : undefined },
              { value: "alert", label: "Fraud alerts", count: counts?.alert },
              { value: "review", label: "Needs review", count: counts?.review },
              { value: "cleared", label: "Cleared", count: counts?.cleared },
              { value: "all", label: "All investigated" },
            ]}
          />
          <span className="spacer" />
          <a className="btn small" href={api.monitor.csvUrl(sid, verdict)} download>
            Export CSV
          </a>
          <a className="btn small" href={href(`streams/${sid}`)}>
            Live view
          </a>
        </div>
        <div className="toolbar">
          <Tabs label="Decision" value={decided} onChange={(v) => { setDecided(v); setPage(0); }} options={[{ value: "any", label: "Any" }, { value: "open", label: "Awaiting decision" }, { value: "done", label: "Decided" }]} />
          <label className="inline-field">
            Sort
            <select className="select" value={sort} onChange={(e) => { setSort(e.target.value); setPage(0); }}>
              <option value="recent">Most recent</option>
              <option value="confidence">Highest confidence</option>
              <option value="amount">Largest amount</option>
            </select>
          </label>
          <span className="spacer" />
          <div className="search">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="11" cy="11" r="7" />
              <path d="M20 20l-4-4" />
            </svg>
            <input className="input" type="search" placeholder="Account, transaction, pattern…" aria-label="Search flagged records" value={q} onChange={(e) => { setQ(e.target.value); setPage(0); }} />
          </div>
        </div>
        <ErrorNote error={error} />
        {loading ? (
          <Loading />
        ) : !data?.rows.length ? (
          <Empty title="Nothing here yet">{s && (s.status === "running" || s.status === "preparing") ? "Flags appear as the monitor works through the data." : "No records match these filters."}</Empty>
        ) : (
          <>
            <div className="table-wrap">
              <table className="table alerts-table">
                <thead>
                  <tr>
                    <th>When</th>
                    <th>Accounts</th>
                    <th className="num">Amount</th>
                    <th>Verdict</th>
                    <th>Confidence</th>
                    <th>Why</th>
                    <th>Decision</th>
                    {data.has_labels && <th>Label</th>}
                  </tr>
                </thead>
                <tbody>
                  {data.rows.map((r) => (
                    <tr key={r.case_id} data-click onClick={() => navigate(`streams/${sid}/cases/${r.case_id}`)}>
                      <td>
                        <a className="row-link" href={href(`streams/${sid}/cases/${r.case_id}`)} onClick={(e) => e.stopPropagation()}>
                          {when(r.txn_time, r.txn_step)}
                        </a>
                        <div className="subtle mono-s">{r.external_id ?? r.txn_id}</div>
                      </td>
                      <td>
                        <Accounts from={r.nameOrig} to={r.nameDest} />
                        <div className="chips" style={{ marginTop: 4 }}>
                          <Badge>{r.type}</Badge>
                          {r.pattern_types && r.pattern_types.split(",").map((p) => <Badge key={p} tone="amber">{p}</Badge>)}
                        </div>
                      </td>
                      <td className="num">{fmt.money(r.amount)}</td>
                      <td>
                        <VerdictBadge v={r.verdict} />
                      </td>
                      <td>
                        <Confidence value={r.confidence} />
                      </td>
                      <td className="why">{r.reason ?? fmt.label(r.claim)}</td>
                      <td>{r.decision == null ? <span className="subtle">open</span> : <Badge tone={r.decision ? "rose" : "teal"}>{r.decision ? "fraud" : "legitimate"}</Badge>}</td>
                      {data.has_labels && <td>{r.truth == null ? "–" : r.truth ? <Badge tone="rose">fraud</Badge> : <Badge tone="muted">legit</Badge>}</td>}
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
