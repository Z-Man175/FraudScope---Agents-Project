import { useState } from "react";
import { api } from "../api";
import { GroupedBars, HBars, SERIES_COLORS } from "../components/charts";
import { Badge, Card, Empty, ErrorNote, Loading, PageHeader, Tabs, fmt } from "../components/ui";
import { useApi } from "../hooks";

const METRICS = [
  { key: "precision", label: "Precision" },
  { key: "recall", label: "Recall" },
  { key: "f1", label: "F1" },
  { key: "pr_auc", label: "PR-AUC" },
];
const ORDER = ["A", "B", "C", "D_memory_off", "D"];

const num = (v: unknown) => (typeof v === "number" && !Number.isNaN(v) ? v : null);

export default function Evaluation() {
  const { data, error, loading } = useApi(() => api.metrics(), []);
  const [subset, setSubset] = useState("all");
  if (loading) return <Loading />;
  if (!data) return <ErrorNote error={error} />;
  if (!data.summary.length)
    return (
      <>
        <PageHeader eyebrow="Results" title="Evaluation" />
        <Card>
          <Empty title="No evaluation yet">Run the evaluate stage.</Empty>
        </Card>
      </>
    );

  const subsets = [...new Set(data.summary.map((r) => String(r.subset)))];
  const rows = data.summary.filter((r) => r.subset === subset).sort((a, b) => ORDER.indexOf(String(a.setup)) - ORDER.indexOf(String(b.setup)));
  const series = rows.map((r) => ({ key: String(r.setup), label: `${r.setup} · ${data.setups[String(r.setup)] ?? ""}`, color: SERIES_COLORS[String(r.setup)] ?? "var(--c-slate)" }));
  const eq = data.explanation_quality;

  return (
    <>
      <PageHeader eyebrow="Results" title="Evaluation">
        <p>
          The same test-period candidates go through each setup: A is the anomaly baseline; B adds the investigation agent; C adds
          the reviewer; D adds verified memory (and D with memory off isolates its effect). Means over {Math.max(1, ...data.summary.map((r) => Number(r.n_runs ?? 1)))} run(s);
          LLM mode: {data.llm_modes.join(", ") || "–"}.
        </p>
      </PageHeader>

      <div className="toolbar">
        <Tabs label="Subset" value={subset} onChange={setSubset} options={subsets.map((s) => ({ value: s, label: fmt.label(s) }))} />
      </div>

      <div className="grid">
        <Card title="Detection quality" span={2}>
          <GroupedBars groups={METRICS.map((m) => ({ label: m.label, values: Object.fromEntries(rows.map((r) => [String(r.setup), num(r[`${m.key}_mean`])])) }))} series={series} />
        </Card>
        <Card title="Analyst workload">
          <p className="subtle" style={{ marginTop: 0 }}>Alerts per confirmed fraud. Lower means less wasted analyst time.</p>
          <HBars format={(v) => v.toFixed(2)} items={rows.map((r) => ({ label: `${r.setup} · ${data.setups[String(r.setup)] ?? ""}`, value: num(r.alerts_per_confirmed_fraud_mean), color: SERIES_COLORS[String(r.setup)] ?? "var(--c-slate)" }))} />
        </Card>
      </div>

      <div className="grid">
        <Card title="All metrics" span={3}>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Setup</th>
                  <th className="num">Alerts</th>
                  <th className="num">TP</th>
                  <th className="num">FP</th>
                  <th className="num">FN</th>
                  <th className="num">Precision</th>
                  <th className="num">Recall</th>
                  <th className="num">F1</th>
                  <th className="num">FPR</th>
                  <th className="num">PR-AUC</th>
                  <th className="num">Alerts / fraud</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => {
                  const best = Math.max(...rows.map((x) => num(x.f1_mean) ?? 0));
                  return (
                    <tr key={String(r.setup)}>
                      <td>
                        <span style={{ display: "inline-flex", gap: 8, alignItems: "center" }}>
                          <i style={{ inlineSize: 10, blockSize: 10, borderRadius: 3, background: SERIES_COLORS[String(r.setup)] }} />
                          <b>{String(r.setup)}</b> <span className="subtle">{data.setups[String(r.setup)]}</span>
                        </span>
                      </td>
                      <td className="num">{fmt.int(num(r.alerts_mean))}</td>
                      <td className="num">{fmt.int(num(r.tp_mean))}</td>
                      <td className="num">{fmt.int(num(r.fp_mean))}</td>
                      <td className="num">{fmt.int(num(r.fn_mean))}</td>
                      <td className="num">{fmt.num(num(r.precision_mean))}</td>
                      <td className="num">{fmt.num(num(r.recall_mean))}</td>
                      <td className="num">
                        {fmt.num(num(r.f1_mean))} {num(r.f1_mean) === best && best > 0 && <Badge tone="teal">best</Badge>}
                      </td>
                      <td className="num">{fmt.num(num(r.fpr_mean), 4)}</td>
                      <td className="num">{fmt.num(num(r.pr_auc_mean))}</td>
                      <td className="num">{fmt.num(num(r.alerts_per_confirmed_fraud_mean), 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      </div>

      <div className="grid">
        <Card title="Is each step a real improvement?">
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Comparison</th>
                  <th className="num">ΔF1</th>
                  <th>95% CI</th>
                  <th className="num">p (bootstrap)</th>
                  <th className="num">p (McNemar)</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(data.stats).map(([k, s]) => {
                  const sig = (s.bootstrap_f1?.p_value ?? 1) < 0.05;
                  return (
                    <tr key={k}>
                      <td>
                        <b>{k.replaceAll("_vs_", " → ")}</b>
                      </td>
                      <td className="num" style={{ color: (s.bootstrap_f1?.diff ?? 0) >= 0 ? "var(--c-teal)" : "var(--c-rose)" }}>
                        {(s.bootstrap_f1?.diff ?? 0) >= 0 ? "+" : ""}
                        {fmt.num(s.bootstrap_f1?.diff)}
                      </td>
                      <td className="subtle">
                        [{fmt.num(s.bootstrap_f1?.ci_low)}, {fmt.num(s.bootstrap_f1?.ci_high)}]
                      </td>
                      <td className="num">
                        {fmt.num(s.bootstrap_f1?.p_value)} {sig ? <Badge tone="teal">significant</Badge> : <Badge tone="muted">n.s.</Badge>}
                      </td>
                      <td className="num">{s.mcnemar?.p_value == null ? "–" : s.mcnemar.p_value < 1e-4 ? "<0.0001" : s.mcnemar.p_value.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Explanation quality">
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Setup</th>
                  <th className="num">Grounded</th>
                  <th className="num">Consistent</th>
                  <th className="num">Memory cited correctly</th>
                </tr>
              </thead>
              <tbody>
                {ORDER.filter((s) => eq[s]).map((s) => (
                  <tr key={s}>
                    <td>
                      <b>{s}</b>
                    </td>
                    <td className="num">{fmt.pct(eq[s].expl_grounded?.mean, 0)}</td>
                    <td className="num">{fmt.pct(eq[s].expl_consistent?.mean, 0)}</td>
                    <td className="num">{eq[s].expl_memory_ok?.mean == null ? <span className="subtle">n/a</span> : fmt.pct(eq[s].expl_memory_ok?.mean, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {data.replay && (
            <p className="subtle" style={{ marginTop: 14 }}>
              Replay check: re-running setup {data.replay.setup} with seed {data.replay.seed} reproduced {data.replay.identical_cases}/{data.replay.cases} cases (
              {fmt.pct(data.replay.replay_consistency, 0)}).
            </p>
          )}
        </Card>
      </div>

      {!!data.timings.length && (
        <div className="grid">
          <Card title="Agent run time per setup" span={3}>
            <HBars format={(v) => `${v.toFixed(1)}s`} items={data.timings.filter((t) => t.run === 0).map((t) => ({ label: `${t.setup} · ${t.cases} cases`, value: t.seconds, color: SERIES_COLORS[t.setup] ?? "var(--c-slate)" }))} />
          </Card>
        </div>
      )}
    </>
  );
}
