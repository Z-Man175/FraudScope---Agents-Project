import { useState } from "react";
import { api } from "../api";
import { AccountFlow, Donut } from "../components/charts";
import { Badge, Card, Empty, ErrorNote, Loading, PageHeader, ScoreBar, Tabs, fmt } from "../components/ui";
import { useApi } from "../hooks";

const COLORS = ["var(--c-violet)", "var(--c-amber)", "var(--c-teal)", "var(--c-rose)", "var(--c-blue)", "var(--c-slate)"];
const SHOW = 60;

export default function Patterns() {
  const [split, setSplit] = useState<"test" | "val" | "train">("test");
  const [type, setType] = useState("");
  const { data, error, loading } = useApi(() => api.patterns(split), [split]);
  const types = Object.keys(data?.counts ?? {});
  const events = (data?.events ?? []).filter((e) => !type || e.pattern_type === type);
  const labelled = events.filter((e) => e.scenario);

  return (
    <>
      <PageHeader eyebrow="Investigate" title="Pattern events">
        <p>
          Multi-transaction behaviour the pattern agent found: bursts, repeated small transfers to one recipient, and money moving
          along account chains. The <i>account_chain</i> family is held out of training, so it tests generalisation.
        </p>
      </PageHeader>
      <ErrorNote error={error} />
      {loading ? (
        <Loading />
      ) : !data?.events.length ? (
        <Card>
          <Empty title="No pattern events">Run the pattern stage.</Empty>
        </Card>
      ) : (
        <>
          <div className="grid">
            <Card title="Events by type">
              <Donut label="events" parts={types.map((t, i) => ({ label: fmt.label(t), value: data.counts[t], color: COLORS[i % COLORS.length] }))} />
            </Card>
            <Card title="Against injected scenarios">
              <dl className="kv">
                <div>
                  <dt>Events overlapping a scenario</dt>
                  <dd>{fmt.int(labelled.length)}</dd>
                </div>
                <div>
                  <dt>…of which fraud</dt>
                  <dd>{fmt.int(labelled.filter((e) => e.scenario?.fraud).length)}</dd>
                </div>
                <div>
                  <dt>…look-alike (legitimate)</dt>
                  <dd>{fmt.int(labelled.filter((e) => e.scenario?.lookalike).length)}</dd>
                </div>
                <div>
                  <dt>Background events</dt>
                  <dd>{fmt.int(events.length - labelled.length)}</dd>
                </div>
              </dl>
              <p className="subtle" style={{ marginTop: 14 }}>
                Look-alikes are legitimate payroll, rent and savings flows that mimic fraud shapes, so the agents cannot rely on the
                shape alone.
              </p>
            </Card>
          </div>
          <div className="toolbar" style={{ marginTop: 18 }}>
            <Tabs label="Split" value={split} onChange={setSplit} options={[{ value: "train", label: "Train" }, { value: "val", label: "Validation" }, { value: "test", label: "Test" }]} />
            <Tabs label="Pattern type" value={type} onChange={setType} options={[{ value: "", label: "All", count: data.events.length }, ...types.map((t) => ({ value: t, label: fmt.label(t), count: data.counts[t] }))]} />
          </div>
          <div className="events">
            {events.slice(0, SHOW).map((e) => (
              <article className="event" key={e.event_id}>
                <header>
                  <h3>{fmt.label(e.pattern_type)}</h3>
                  <span className="chips">
                    {e.scenario && <Badge tone={e.scenario.fraud ? "rose" : "teal"}>{e.scenario.fraud ? "fraud scenario" : "look-alike"}</Badge>}
                    <Badge tone="muted">{`steps ${e.window_start}–${e.window_end}`}</Badge>
                  </span>
                </header>
                <AccountFlow accounts={e.involved_accounts} steps={e.pattern_type === "account_chain" ? e.involved_steps : undefined} />
                <p>{e.reason}</p>
                <span style={{ display: "flex", alignItems: "center", gap: 10 }}>
                  <ScoreBar value={e.pattern_score} tone="amber" /> <span className="subtle">score {fmt.num(e.pattern_score, 2)} · {e.txn_ids.length} txns</span>
                </span>
              </article>
            ))}
          </div>
          {events.length > SHOW && (
            <p className="subtle" style={{ marginTop: 14 }}>
              Showing the {SHOW} highest-scoring of {fmt.int(events.length)} events.
            </p>
          )}
        </>
      )}
    </>
  );
}
