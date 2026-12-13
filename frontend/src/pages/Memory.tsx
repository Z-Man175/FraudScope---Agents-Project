import { useState } from "react";
import { api, type MemoryHint } from "../api";
import { Donut } from "../components/charts";
import { Badge, Card, Empty, ErrorNote, Loading, Modal, Mono, PageHeader, ScoreBar, Stat, Tabs, fmt } from "../components/ui";
import { useApi, useDebounced } from "../hooks";

function VersionHistory({ caseId }: { caseId: string }) {
  const { data, error, loading } = useApi(() => api.memoryCase(caseId), [caseId]);
  if (loading) return <Loading />;
  if (!data) return <ErrorNote error={error} />;
  return (
    <ol className="timeline">
      {data.versions.map((v) => (
        <li key={v.version}>
          <b>Version {v.version}</b> <Badge>{v.status}</Badge> <Badge>{v.outcome}</Badge>{" "}
          {v.chain_check === true && <Badge tone="teal">✓ matches chain</Badge>}
          {v.chain_check === false && <Badge tone="rose">✗ does not match chain</Badge>}
          {v.chain_check === null && <Badge tone="muted">chain not reachable</Badge>}
          <p>
            record <Mono>{fmt.short(v.record_id, 10)}</Mono>
          </p>
          <p>
            commitment <Mono title={v.commitment}>{fmt.short(v.commitment, 12)}</Mono>
          </p>
          {v.tx_hash && (
            <p>
              anchor tx <Mono title={v.tx_hash}>{fmt.short(v.tx_hash, 12)}</Mono>
            </p>
          )}
          {v.correction_reason && <p>Correction: {v.correction_reason}</p>}
        </li>
      ))}
    </ol>
  );
}

function Search() {
  const [txn, setTxn] = useState("");
  const [text, setText] = useState("");
  const [res, setRes] = useState<{ hits: MemoryHint[]; ms: number }>();
  const [err, setErr] = useState<string>();
  const [busy, setBusy] = useState(false);
  const go = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setErr(undefined);
    try {
      setRes(await api.memorySearch({ txn_id: txn || undefined, query_text: text || undefined }));
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <form className="form-grid" onSubmit={go}>
        <label>
          Candidate transaction id
          <input className="input" value={txn} onChange={(e) => setTxn(e.target.value)} placeholder="e.g. SYN_0003622" />
        </label>
        <label>
          …or describe a case
          <input className="input" value={text} onChange={(e) => setText(e.target.value)} placeholder="many small transfers to one recipient" />
        </label>
        <span style={{ alignSelf: "end" }}>
          <button className="btn primary" disabled={busy || (!txn && !text)}>
            {busy ? "Searching…" : "Retrieve"}
          </button>
        </span>
      </form>
      <ErrorNote error={err} />
      {res && (
        <>
          <p className="subtle">
            {res.hits.length} verified hit{res.hits.length === 1 ? "" : "s"} in {res.ms} ms. Only confirmed cases from before the query's step are eligible.
          </p>
          {res.hits.map((h) => (
            <article className="hint" key={`${h.case_id}-${h.version}`}>
              <header className="hint-head">
                <span className="chips">
                  <b>{h.case_id}</b> <Badge>{h.outcome}</Badge>
                  {h.pattern_types?.map((p) => <Badge key={p} tone="amber">{p}</Badge>)}
                </span>
                <span className="subtle">score {fmt.num(h.score)}</span>
              </header>
              <ScoreBar value={h.score} tone="teal" />
              {h.score_reasons && <p className="subtle" style={{ margin: 0 }}>{h.score_reasons}</p>}
            </article>
          ))}
        </>
      )}
    </>
  );
}

export default function Memory() {
  const [outcome, setOutcome] = useState("");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<string | null>(null);
  const dq = useDebounced(q);
  const { data, error, loading } = useApi(() => api.memory({ outcome, q: dq, limit: 200 }), [outcome, dq]);

  return (
    <>
      <PageHeader eyebrow="Trust" title="Verified memory">
        <p>
          Confirmed past cases the agents can learn from. A case only enters memory after an authorised verifier confirms its
          outcome, and every version is committed to the chain, so a quietly edited record is caught before it can mislead an
          investigation.
        </p>
      </PageHeader>
      <ErrorNote error={error} />
      {loading ? (
        <Loading />
      ) : !data?.available ? (
        <Card>
          <Empty title="No memory store yet">Run the evaluate stage. It seeds memory from confirmed training cases.</Empty>
        </Card>
      ) : (
        <>
          {!data.verified_against_chain && (
            <p className="note" style={{ marginBottom: 18 }}>
              This store was anchored on the in-process contract mirror ({data.chain}), which is not kept after the run. Records are
              shown, but they are not re-checked against a chain here. Run the evaluate stage with the Web3 chain to verify live.
            </p>
          )}
          <div className="stats">
            <Stat label="Eligible" value={data.counts?.eligible ?? 0} tone="teal" />
            <Stat label="Superseded" value={data.counts?.superseded ?? 0} />
            <Stat label="Quarantined" value={data.counts?.quarantined ?? 0} tone="rose" />
            <Stat label="Pending anchor" value={data.counts?.pending_anchor ?? 0} tone="amber" />
          </div>
          <div className="grid">
            <Card title="Outcomes">
              <Donut
                label="eligible"
                parts={Object.entries(data.by_outcome ?? {}).map(([k, v]) => ({ label: k, value: v, color: k === "fraud" ? "var(--c-rose)" : "var(--c-teal)" }))}
              />
            </Card>
            <Card title="Retrieve similar cases" span={2}>
              <Search />
            </Card>
          </div>
          <div className="grid">
            <Card
              span={3}
              title={`Records · ${fmt.int(data.total)}`}
              actions={
                <>
                  <Tabs label="Outcome" value={outcome} onChange={setOutcome} options={[{ value: "", label: "All" }, { value: "fraud", label: "Fraud" }, { value: "legitimate", label: "Legitimate" }]} />
                  <input className="input" type="search" placeholder="Search case or pattern" aria-label="Search memory" value={q} onChange={(e) => setQ(e.target.value)} />
                </>
              }
            >
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Case</th>
                      <th className="num">v</th>
                      <th>Status</th>
                      <th>Outcome</th>
                      <th>Patterns</th>
                      <th className="num">Amount</th>
                      <th className="num">Step</th>
                      <th>Commitment</th>
                      <th>Quality</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.items?.map((m) => (
                      <tr key={`${m.case_id}-${m.version}`} data-click onClick={() => setOpen(m.case_id)}>
                        <td>
                          <button type="button" className="row-link" style={{ background: "none", border: 0, padding: 0, cursor: "pointer" }} onClick={(e) => { e.stopPropagation(); setOpen(m.case_id); }}>
                            {m.case_id}
                          </button>
                        </td>
                        <td className="num">{m.version}</td>
                        <td>
                          <Badge>{m.status}</Badge>
                        </td>
                        <td>
                          <Badge>{m.outcome}</Badge>
                        </td>
                        <td className="subtle">{m.pattern_types || "–"}</td>
                        <td className="num">{fmt.money(m.amount)}</td>
                        <td className="num">{m.event_step}</td>
                        <td>
                          <Mono title={m.commitment}>{fmt.short(m.commitment, 8)}</Mono>
                        </td>
                        <td>
                          <ScoreBar value={m.quality} tone="teal" />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Card>
          </div>
          {!!data.alerts?.length && (
            <div className="grid">
              <Card title="Integrity alerts" span={3}>
                <ul className="list" data-tone="rose">
                  {data.alerts.map((a, i) => (
                    <li key={i}>
                      <b>{fmt.label(a.kind)}</b> {a.case_id && <Mono>{a.case_id}</Mono>} <span className="subtle">{a.detail}</span>
                    </li>
                  ))}
                </ul>
              </Card>
            </div>
          )}
        </>
      )}
      <Modal open={open !== null} onClose={() => setOpen(null)} title={open ? `Memory record ${open}` : ""}>
        {open && <VersionHistory caseId={open} />}
      </Modal>
    </>
  );
}
