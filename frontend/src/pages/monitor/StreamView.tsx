import { useState } from "react";
import { api } from "../../api";
import { Card, ErrorNote, Loading, Stat, fmt } from "../../components/ui";
import { useApi } from "../../hooks";
import { href } from "../../router";
import { AlertFeed, HourlyChart, Progress, StatusPill, isActive, streamClock } from "./common";
import { IngestSnippet } from "./Connect";

export default function StreamView({ sid }: { sid: string }) {
  const [poll, setPoll] = useState(1500);
  const { data, error, loading, reload } = useApi(() => api.monitor.stream(sid, 30), [sid], poll);
  const [busy, setBusy] = useState(false);
  const s = data?.stream;
  if (s && !isActive(s) && poll !== 10000) setPoll(10000);
  if (s && isActive(s) && poll !== 1500) setPoll(1500);

  const act = async (a: "pause" | "resume" | "stop") => {
    setBusy(true);
    try {
      await api.monitor.control(sid, a);
    } finally {
      setBusy(false);
      reload();
    }
  };

  if (loading) return <Loading />;
  if (!s) return <ErrorNote error={error ?? "Stream not found"} />;
  const c = s.counts;
  const flagged = c.alerts + c.review;

  return (
    <>
      <header className="page-header stream-header">
        <p className="eyebrow">
          <a href={href("")}>Monitor</a> / {s.kind === "live" ? "Live feed" : "Replay"}
        </p>
        <div className="stream-title">
          <h1 tabIndex={-1}>{s.name}</h1>
          <StatusPill status={s.status} />
        </div>
        <div className="stream-actions">
          {s.status === "running" && (
            <button type="button" className="btn" disabled={busy} onClick={() => act("pause")}>
              Pause
            </button>
          )}
          {s.status === "paused" && (
            <button type="button" className="btn primary" disabled={busy} onClick={() => act("resume")}>
              Resume
            </button>
          )}
          {(s.status === "running" || s.status === "paused") && (
            <button type="button" className="btn" disabled={busy} onClick={() => act("stop")}>
              Stop
            </button>
          )}
          <a className="btn" href={href(`streams/${sid}/alerts`)}>
            All flagged records ({fmt.int(flagged)})
          </a>
          <a className="btn" href={api.monitor.csvUrl(sid)} download>
            Export CSV
          </a>
        </div>
      </header>
      <ErrorNote error={error} />
      {s.error && <p className="error-note" role="alert">{s.error}</p>}
      {s.status === "interrupted" && <p className="error-note">{s.phase} The results so far are kept; upload the file again to continue.</p>}

      {s.status === "preparing" ? (
        <Card title="Getting the data ready">
          <p className="loading" role="status">
            <span className="spinner" aria-hidden="true" />
            {s.phase || "Starting"}…
          </p>
          {s.rows_total > 0 && <p className="subtle">{fmt.int(s.rows_total)} transactions after cleaning{Object.keys(s.dropped).length ? `; dropped ${Object.entries(s.dropped).map(([k, v]) => `${fmt.int(v)} with ${k}`).join(", ")}` : ""}.</p>}
        </Card>
      ) : (
        <>
          <div className="clock">
            <div>
              <span className="clock-label">Data time</span>
              <b className="clock-time">{streamClock(s)}</b>
            </div>
            {s.kind === "replay" && (
              <div className="clock-progress">
                <Progress value={s.progress} label="Replay progress" />
                <span className="subtle">
                  {fmt.int(s.rows_seen)} of {fmt.int(s.rows_total)} transactions · {fmt.pct(s.progress, 0)}
                </span>
              </div>
            )}
          </div>
          <div className="stats">
            <Stat label="Transactions checked" value={s.rows_seen} />
            <Stat label="Sent to the agents" value={c.investigated} hint={`top ${s.max_cases_per_hour} of each hour by the team's ranking`} />
            <Stat label="Fraud alerts" value={c.alerts} tone="rose" hint="approved by the reviewer" />
            <Stat label="Needs review" value={c.review} tone="amber" hint="escalated: evidence is mixed" />
            <Stat label="Cleared by reviewer" value={c.cleared} tone="teal" hint="investigated, judged legitimate" />
            {s.has_labels ? (
              <Stat label="Known fraud caught" value={c.true_alerts} tone="violet" hint={`of ${fmt.int(c.labelled_fraud_seen)} labelled so far`} />
            ) : (
              <Stat label="Your decisions" value={s.decided} tone="violet" hint="written to verified memory" />
            )}
          </div>

          <div className="grid live-grid">
            <Card title="Activity by hour" span={2} className="chart-card">
              <HourlyChart series={data.series} />
              <p className="subtle">
                Each hour is one batch: the anomaly agent's blended score and the pattern agent's flags are ranked with the team's ranking, and the top {s.max_cases_per_hour} go to the
                investigator and reviewer with verified memory.
              </p>
            </Card>
            <Card title={`Latest flags`} actions={<a href={href(`streams/${sid}/alerts`)}>See all</a>} className="feed-card">
              <AlertFeed sid={sid} rows={data.feed} hasLabels={s.has_labels} />
            </Card>
          </div>
          {s.kind === "live" && (
            <div className="grid">
              <Card title="Push transactions to this feed" span={3}>
                <IngestSnippet sid={sid} />
              </Card>
            </div>
          )}
        </>
      )}
    </>
  );
}
