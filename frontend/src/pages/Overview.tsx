import { api } from "../api";
import { Donut, Funnel, GroupedBars, SERIES_COLORS } from "../components/charts";
import { Badge, Card, Empty, ErrorNote, Loading, Mono, Stat, fmt } from "../components/ui";
import { useApi } from "../hooks";
import { href } from "../router";

export default function Overview() {
  const { data, error, loading } = useApi(() => api.overview(), [], 15000);
  if (loading) return <Loading label="Loading overview" />;
  if (!data) return <ErrorNote error={error ?? "No data"} />;

  const totalRows = Object.values(data.splits).reduce((a, s) => a + s.rows, 0);
  const totalFraud = Object.values(data.splits).reduce((a, s) => a + s.fraud, 0);
  const test = data.splits.test;
  const d = data.setups.find((s) => s.setup === "D");
  const a = data.setups.find((s) => s.setup === "A");
  const doneStages = data.stages.filter((s) => s.status === "done" || s.outputs_present).length;
  const hasData = totalRows > 0;
  const maxSplit = Math.max(1, ...Object.values(data.splits).map((s) => s.rows));

  return (
    <>
      <section className="hero">
        <svg className="hero-arrow" viewBox="0 0 64 64" aria-hidden="true">
          <defs>
            <linearGradient id="arrowGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0" stopColor="#fe4101" />
              <stop offset="1" stopColor="#701800" />
            </linearGradient>
          </defs>
          <path d="M8 4h52v52H44V31.3L15.3 60 4 48.7 32.7 20H8z" fill="url(#arrowGrad)" transform="rotate(180 32 32)" />
        </svg>
        <p className="eyebrow">Agentic fraud investigation</p>
        <h1 className="hero-title" tabIndex={-1}>
          Fraud, explained & verified
        </h1>
        <p>
          From millions of transactions to a handful of explained, verified alerts. FraudScope ranks suspicious payments with anomaly and pattern agents, sends the top candidates to an investigation
          agent and a reviewer, and lets them learn from past cases through a memory whose every record is anchored on a
          permissioned blockchain.
        </p>
        <div className="hero-actions">
          <a className="btn primary" href={href("cases")}>
            Explore cases
          </a>
          <a className="btn" href={href("pipeline")}>
            {hasData ? "Pipeline status" : "Run the pipeline"}
          </a>
          <a className="btn" href={href("evaluation")}>
            Compare setups
          </a>
        </div>
      </section>

      {!data.data_source.present && !hasData && (
        <Card>
          <Empty title="No data yet">
            <p>
              Put the PaySim CSV at <Mono>{data.data_source.csv}</Mono>, then run the pipeline from the Pipeline page or with{" "}
              <Mono>python -m src.cli run</Mono>.
            </p>
          </Empty>
        </Card>
      )}

      {hasData && (
        <>
          <div className="stats">
            <Stat label="Transactions" value={totalRows} hint={`${fmt.int(totalFraud)} labelled fraud`} />
            <Stat label="Test transactions" value={test?.rows} hint={test ? `steps ${test.step_min}–${test.step_max}` : undefined} tone="teal" />
            <Stat label="Ranked candidates" value={data.candidates.count} hint={`${fmt.int(data.candidates.fraud)} truly fraud`} tone="amber" />
            <Stat label="F1 · full system" value={d?.f1 ?? null} format={(n) => n.toFixed(3)} hint={a?.f1 != null ? `baseline ${a.f1.toFixed(3)}` : undefined} tone="rose" />
            <Stat label="Verified memories" value={data.memory?.eligible ?? null} hint={data.memory ? `${fmt.label(data.memory.chain ?? "")}` : "run evaluate"} />
          </div>

          <div className="grid grid-3">
            <Card title="Investigation funnel" span={2}>
              <Funnel
                stages={[
                  { label: "Test-period transactions", value: test?.rows ?? 0 },
                  { label: "Ranked candidates (anomaly + pattern)", value: data.candidates.count },
                  { label: "Investigated by agents", value: data.evaluation.n_candidates ?? data.candidates.count, note: data.evaluation.llm_modes?.length ? `LLM: ${data.evaluation.llm_modes.join(", ")}` : undefined },
                  { label: "Alerts raised (full system)", value: Math.round(d?.alerts ?? 0), note: d?.tp != null ? `${Math.round(d.tp)} of them confirmed fraud` : undefined },
                ]}
              />
            </Card>
            <Card title="Why each candidate was ranked">
              <Donut
                label="candidates"
                parts={[
                  { label: "Anomaly only", value: data.candidates.by_source.anomaly ?? 0, color: "var(--c-violet)" },
                  { label: "Pattern only", value: data.candidates.by_source.pattern ?? 0, color: "var(--c-amber)" },
                  { label: "Both", value: data.candidates.by_source.both ?? 0, color: "var(--c-rose)" },
                ]}
              />
            </Card>
          </div>

          <div className="grid grid-3">
            <Card title="Setup comparison · all test transactions" span={2} actions={<a href={href("evaluation")}>Details →</a>}>
              {data.setups.length ? (
                <GroupedBars
                  groups={["precision", "recall", "f1", "pr_auc"].map((m) => ({
                    label: m === "pr_auc" ? "PR-AUC" : m[0].toUpperCase() + m.slice(1),
                    values: Object.fromEntries(data.setups.map((s) => [s.setup, s[m as "f1"]])),
                  }))}
                  series={data.setups.map((s) => ({ key: s.setup, label: `${s.setup} · ${s.label}`, color: SERIES_COLORS[s.setup] ?? "var(--c-slate)" }))}
                />
              ) : (
                <Empty title="No evaluation yet">Run the evaluate stage to compare setups A–D.</Empty>
              )}
            </Card>
            <Card title="Chronological splits">
              <div className="split-bars">
                {Object.entries(data.splits).map(([name, s]) => (
                  <div className="split-row" key={name}>
                    <b style={{ textTransform: "capitalize" }}>{name}</b>
                    <span className="track">
                      <span className="fill" style={{ inlineSize: `${(s.rows / maxSplit) * 100}%` }} />
                    </span>
                    <span className="subtle">
                      {fmt.int(s.rows)} · {fmt.pct(s.fraud / Math.max(1, s.rows), 2)} fraud
                    </span>
                  </div>
                ))}
              </div>
              <p className="subtle" style={{ marginTop: 14 }}>
                Steps are hours. Train, validation and test never overlap in time, so no feature sees the future.
              </p>
            </Card>
          </div>
        </>
      )}

      <div className="grid">
        <Card title="Pipeline" actions={<Badge tone={doneStages === data.stages.length ? "teal" : "amber"}>{`${doneStages}/${data.stages.length} stages`}</Badge>}>
          <ol className="stages">
            {data.stages.map((s) => (
              <li key={s.stage} className="stage" data-status={s.outputs_present && s.status === "pending" ? "done" : s.status}>
                <span className="stage-title">
                  {s.stage} <span className="subtle">{s.owner}</span>
                </span>
                <span className="stage-meta">{s.seconds != null ? fmt.secs(s.seconds) : ""}</span>
                <span className="stage-desc">{s.description}</span>
              </li>
            ))}
          </ol>
        </Card>
        <Card title="The team">
          <ul className="team">
            {data.team.map((m) => (
              <li key={m.name}>
                <span className="avatar" aria-hidden="true">
                  {m.name[0]}
                </span>
                <b>{m.name}</b>
                <small>{m.role}</small>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </>
  );
}
