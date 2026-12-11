import { api, type CaseRecord, type Explanation, type MemoryHint } from "../api";
import { AccountFlow } from "../components/charts";
import { Badge, Card, ErrorNote, KeyVals, Loading, Mono, PageHeader, ScoreBar, fmt } from "../components/ui";
import { useApi } from "../hooks";
import { href } from "../router";

function Gauge({ value, label }: { value: number; label: string }) {
  const tone = value >= 0.7 ? "var(--c-rose)" : value >= 0.4 ? "var(--c-amber)" : "var(--c-teal)";
  return (
    <div className="gauge" style={{ ["--v" as string]: value, ["--tone" as string]: tone }} role="img" aria-label={`${label} ${Math.round(value * 100)}%`}>
      <span>{Math.round(value * 100)}%</span>
      <small>{label}</small>
    </div>
  );
}

function HintCard({ h }: { h: MemoryHint }) {
  return (
    <article className="hint">
      <header className="hint-head">
        <span style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <b>{h.case_id}</b>
          <Badge>{h.outcome}</Badge>
          {h.pattern_types?.map((p) => (
            <Badge key={p} tone="amber">
              {p}
            </Badge>
          ))}
        </span>
        <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
          {h.integrity?.verified ? <Badge tone="teal">✓ chain-verified</Badge> : <Badge tone="muted">not chain-checked</Badge>}
          <span className="subtle">score {fmt.num(h.score)}</span>
        </span>
      </header>
      {h.score_breakdown && (
        <div className="breakdown">
          {Object.entries(h.score_breakdown).map(([k, v]) => (
            <div key={k}>
              <span>{fmt.label(k)}</span>
              <ScoreBar value={v} tone="teal" label={`${k}: ${v}`} />
            </div>
          ))}
        </div>
      )}
      {h.score_reasons && <p className="subtle" style={{ margin: 0 }}>{h.score_reasons}</p>}
      {h.integrity?.tx_hash && (
        <p className="subtle" style={{ margin: 0 }}>
          anchor tx <Mono title={h.integrity.tx_hash}>{fmt.short(h.integrity.tx_hash, 10)}</Mono>
        </p>
      )}
    </article>
  );
}

function ToolSummary({ name, data }: { name: string; data: Record<string, unknown> }) {
  const scalars = Object.entries(data).filter(([, v]) => v === null || ["string", "number", "boolean"].includes(typeof v));
  return (
    <details className="hint">
      <summary style={{ cursor: "pointer", fontWeight: 600 }}>{fmt.label(name)}</summary>
      <KeyVals items={scalars.map(([k, v]) => [fmt.label(k), typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(2)) : String(v ?? "–")])} />
    </details>
  );
}

/** The investigation itself: claim, evidence, reviewer rounds, tools and memory. Shared by the case page and live runs. */
export function CaseBody({ record, explanation }: { record: CaseRecord; explanation?: Explanation }) {
  const c = record.case;
  const ds = c.detector_scores ?? {};
  const linked = c.tool_summaries?.linked_accounts as { outgoing_hops?: Record<string, string[]> } | undefined;
  const flow = [c.account_ids?.nameOrig, ...(linked?.outgoing_hops ? Object.values(linked.outgoing_hops).map((h) => h[0]) : [c.account_ids?.nameDest])].filter(Boolean) as string[];

  return (
    <>
      <div className="grid">
        <Card title="Verdict" span={2}>
          <div className="case-hero">
            <div style={{ display: "grid", gap: 10 }}>
              <div className="chips">
                <Badge>{record.status}</Badge>
                <Badge tone={c.claim === "likely_fraud" ? "rose" : c.claim === "likely_legitimate" ? "teal" : "amber"}>{c.claim}</Badge>
                {record.reviewer_verdict && <Badge tone="violet">{`reviewer: ${record.reviewer_verdict}`}</Badge>}
                {record.final_label != null && <Badge tone={record.final_label ? "rose" : "teal"}>{record.final_label ? "confirmed fraud" : "confirmed legitimate"}</Badge>}
              </div>
              <AccountFlow accounts={[...new Set(flow)]} />
              <p className="subtle" style={{ margin: 0 }}>
                {record.evidence_rounds_used} extra evidence round{record.evidence_rounds_used === 1 ? "" : "s"} · model {c.model_version ?? "–"} · prompt {c.prompt_version ?? "–"}
              </p>
            </div>
            <Gauge value={c.confidence ?? 0} label="confidence" />
          </div>
        </Card>
        {explanation && (
          <Card title="Explanation quality">
            {(
              [
                ["Grounded in tool output", explanation.grounded],
                ["Consistent with the claim", explanation.consistent],
                ["Memory cited correctly", explanation.memory_ok],
              ] as [string, number | null][]
            ).map(([k, v]) => (
              <div className="meter-row" key={k}>
                <span>{k}</span>
                <b>{v == null ? "n/a" : fmt.pct(v, 0)}</b>
                <ScoreBar value={v ?? 0} tone={v == null ? "violet" : v >= 0.9 ? "teal" : v >= 0.6 ? "amber" : "rose"} />
              </div>
            ))}
          </Card>
        )}
      </div>

      <div className="grid">
        <Card title="Evidence for">
          {c.evidence_for?.length ? (
            <ul className="list" data-tone="rose">
              {c.evidence_for.map((e, i) => (
                <li key={i}>{e}</li>
              ))}
            </ul>
          ) : (
            <p className="subtle">None.</p>
          )}
        </Card>
        <Card title="Evidence against">
          {c.evidence_against?.length ? (
            <ul className="list" data-tone="teal">
              {c.evidence_against.map((e, i) => (
                <li key={i}>{e}</li>
              ))}
            </ul>
          ) : (
            <p className="subtle">None.</p>
          )}
        </Card>
      </div>

      <div className="grid">
        <Card title="Reviewer rounds">
          {record.review_history?.length ? (
            <ol className="timeline">
              {record.review_history.map((r) => (
                <li key={r.round}>
                  <b>Round {r.round}</b> <Badge tone={r.verdict === "approve" ? "rose" : r.verdict === "reject" ? "teal" : "amber"}>{r.verdict}</Badge>
                  <p>{r.reason}</p>
                  {!!r.evidence_requests?.length && (
                    <p className="subtle">
                      Asked for: {r.evidence_requests.map((x) => (typeof x === "string" ? x : x.request_type ?? JSON.stringify(x))).join(", ")}
                    </p>
                  )}
                </li>
              ))}
            </ol>
          ) : (
            <p className="subtle">No reviewer in this setup.</p>
          )}
        </Card>
        <Card title="Detector signals">
          {(
            [
              ["Combined anomaly", ds.combined_anomaly_score],
              ["Setup A probability", ds.setup_a_gb_prob],
              ["Pattern score", ds.pattern_score],
              ["Ranking score", ds.ranking_score],
            ] as [string, number | string | undefined][]
          ).map(([k, v]) => (
            <div className="meter-row" key={k}>
              <span>{k}</span>
              <b>{typeof v === "number" ? v.toFixed(3) : "–"}</b>
              <ScoreBar value={typeof v === "number" ? v : 0} tone={typeof v === "number" && v > 0.7 ? "rose" : "violet"} />
            </div>
          ))}
          {ds.pattern_reasons && (
            <p className="subtle" style={{ marginTop: 12 }}>
              {String(ds.pattern_reasons)}
            </p>
          )}
        </Card>
      </div>

      <div className="grid">
        <Card title={`Verified memory hints · ${c.memory_hints?.length ?? 0}`}>
          {c.memory_hints?.length ? c.memory_hints.map((h) => <HintCard key={`${h.case_id}-${h.version}`} h={h} />) : <p className="subtle">No memory used (setups B, C and D with memory off), or nothing similar was confirmed before this case.</p>}
        </Card>
        <Card title="Investigation tools">
          {Object.entries(c.tool_summaries ?? {}).map(([k, v]) => (
            <ToolSummary key={k} name={k} data={v} />
          ))}
        </Card>
      </div>
    </>
  );
}

export default function CaseDetail({ setup, caseId }: { setup: string; caseId: string }) {
  const { data, error, loading } = useApi(() => api.caseDetail(setup, caseId), [setup, caseId]);
  return (
    <>
      <p style={{ margin: "0 0 10px" }}>
        <a href={href(`cases/${setup}`)}>← All cases in setup {setup}</a>
      </p>
      <PageHeader eyebrow={`Case · setup ${setup}`} title={caseId}>
        {data?.candidate && (
          <p>
            {data.candidate.type} of {fmt.money(data.candidate.amount)} at step {data.candidate.step}, rank {data.candidate.rank} of the candidates.
          </p>
        )}
      </PageHeader>
      <ErrorNote error={error} />
      {loading && <Loading label="Loading case" />}
      {data && (
        <>
          {Object.keys(data.across_setups).length > 1 && (
            <div className="grid">
              <Card title="Same transaction under each setup" span={3}>
                <div className="chips">
                  {Object.entries(data.across_setups).map(([s, v]) => (
                    <a key={s} href={href(`cases/${s}/${caseId}`)} className="hint" style={{ minInlineSize: 180, textDecoration: "none", color: "inherit", outline: s === setup ? "1px solid var(--c-violet)" : undefined }}>
                      <b>Setup {s}</b>
                      <Badge>{v.status}</Badge>
                      <span className="subtle">confidence {fmt.pct(v.confidence, 0)}</span>
                    </a>
                  ))}
                </div>
              </Card>
            </div>
          )}
          <CaseBody record={data.record} explanation={data.explanation} />
        </>
      )}
    </>
  );
}
