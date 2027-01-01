import { useMemo } from "react";
import type { AlertRow, HourPoint, StreamStatus, StreamSummary, Verdict } from "../../api";
import { Badge, Dot, fmt } from "../../components/ui";
import { href } from "../../router";

/** "2026-03-01 14:00" for real timestamps, "Day 3 · 14:00" for hour steps (PaySim). */
export function when(iso: string | null | undefined, step: number | null | undefined): string {
  if (iso) return iso.replace("T", " ").slice(0, 16);
  if (step == null) return "–";
  const h = Math.max(0, step - 1);
  return `Day ${Math.floor(h / 24) + 1} · ${String(h % 24).padStart(2, "0")}:00`;
}

export function streamClock(s: StreamSummary): string {
  if (s.current_step == null) {
    if (s.status === "preparing") return "Preparing";
    if (s.status === "running") return "Checking hour 1";  // the agents are investigating the first hour
    return "Not started";
  }
  if (s.start_time) {
    const t = new Date(new Date(s.start_time + (s.start_time.endsWith("Z") ? "" : "Z")).getTime() + (s.current_step - 1) * 3600_000);
    return t.toISOString().replace("T", " ").slice(0, 16);
  }
  return when(null, s.current_step);
}

const VERDICT: Record<Verdict, { label: string; tone: string }> = {
  alert: { label: "Fraud alert", tone: "rose" },
  review: { label: "Needs review", tone: "amber" },
  cleared: { label: "Cleared", tone: "teal" },
};

export const VerdictBadge = ({ v }: { v: Verdict }) => <Badge tone={VERDICT[v].tone}>{VERDICT[v].label}</Badge>;

const STATUS: Record<StreamStatus, { label: string; tone: string; pulse?: boolean }> = {
  preparing: { label: "Preparing", tone: "amber", pulse: true },
  ready: { label: "Ready", tone: "amber" },
  running: { label: "Monitoring", tone: "violet", pulse: true },
  paused: { label: "Paused", tone: "amber" },
  done: { label: "Finished", tone: "teal" },
  stopped: { label: "Stopped", tone: "muted" },
  failed: { label: "Failed", tone: "rose" },
  interrupted: { label: "Interrupted", tone: "muted" },
};

export function StatusPill({ status }: { status: StreamStatus }) {
  const s = STATUS[status] ?? { label: status, tone: "muted" };
  return (
    <span className="status-pill" data-tone={s.tone}>
      <Dot tone={s.tone} pulse={s.pulse} label={s.label} />
      {s.label}
    </span>
  );
}

export const isActive = (s: StreamSummary) => s.status === "running" || s.status === "preparing" || s.status === "paused";

/** Confidence as a number plus a small meter; the band says how strongly the agents lean towards fraud. */
export function Confidence({ value, big = false }: { value: number | null | undefined; big?: boolean }) {
  if (value == null) return <span className="subtle">–</span>;
  const band = value >= 0.75 ? "high" : value >= 0.5 ? "medium" : "low";
  return (
    <span className={`confidence ${big ? "big" : ""}`} data-band={band} title={`Investigator's fraud confidence ${fmt.pct(value, 0)} (${band})`}>
      <b>{fmt.pct(value, 0)}</b>
      <span className="confidence-meter" aria-hidden="true">
        <span style={{ inlineSize: `${Math.round(value * 100)}%` }} />
      </span>
      {big && <small className="confidence-caption">fraud confidence</small>}
    </span>
  );
}

/** Two aligned bar rows per hour: transactions checked (grey) and flags raised (orange). */
export function HourlyChart({ series, hours = 96 }: { series: HourPoint[]; hours?: number }) {
  const pts = series.slice(-hours);
  const { maxT, maxA } = useMemo(
    () => ({ maxT: Math.max(1, ...pts.map((p) => p.txns)), maxA: Math.max(1, ...pts.map((p) => p.alerts + p.review)) }),
    [pts],
  );
  if (!pts.length) return <p className="subtle chart-empty">The chart fills in as hours of data are processed.</p>;
  const W = 720;
  const bw = W / Math.max(pts.length, 24);
  const topH = 90;
  const botH = 60;
  const gap = 18;
  return (
    <figure className="hourly">
      <svg viewBox={`0 0 ${W} ${topH + gap + botH + 16}`} role="img" aria-label={`Transactions and flags for the last ${pts.length} hours`}>
        <text x="0" y="10" className="axis-note">
          transactions / hour · max {fmt.int(maxT)}
        </text>
        <text x="0" y={topH + gap + 6} className="axis-note">
          flags / hour · max {fmt.int(maxA)}
        </text>
        {pts.map((p, i) => {
          const x = i * bw;
          const th = Math.max(1, (p.txns / maxT) * (topH - 18));
          const ah = ((p.alerts + p.review) / maxA) * (botH - 14);
          const label = `${when(p.time, p.step)}: ${p.txns} transactions, ${p.candidates} candidates, ${p.alerts} alerts, ${p.review} to review`;
          return (
            <g key={p.step}>
              <title>{label}</title>
              <rect x={x + 1} y={topH - th} width={Math.max(1, bw - 2)} height={th} className="bar-txn" />
              {ah > 0 && <rect x={x + 1} y={topH + gap + botH - ah} width={Math.max(1, bw - 2)} height={ah} className="bar-alert" rx="1" />}
            </g>
          );
        })}
        <line x1="0" x2={W} y1={topH + 0.5} y2={topH + 0.5} className="baseline" />
        <line x1="0" x2={W} y1={topH + gap + botH + 0.5} y2={topH + gap + botH + 0.5} className="baseline" />
        <text x="0" y={topH + gap + botH + 14} className="axis-note">
          {when(pts[0].time, pts[0].step)}
        </text>
        <text x={W} y={topH + gap + botH + 14} className="axis-note" textAnchor="end">
          {when(pts[pts.length - 1].time, pts[pts.length - 1].step)}
        </text>
      </svg>
    </figure>
  );
}

export function Accounts({ from, to }: { from: string; to: string }) {
  return (
    <span className="accounts">
      <code title="Sender">{from}</code>
      <svg viewBox="0 0 24 24" aria-label="sent to">
        <path d="M4 12h15M14 7l5 5-5 5" />
      </svg>
      <code title="Receiver">{to}</code>
    </span>
  );
}

/** Newest flags first; new items slide in. */
export function AlertFeed({ sid, rows, hasLabels }: { sid: string; rows: AlertRow[]; hasLabels: boolean }) {
  if (!rows.length) return <p className="subtle chart-empty">No flags yet. Each one appears here the moment the agents raise it.</p>;
  return (
    <ol className="feed" aria-live="polite" aria-relevant="additions">
      {rows.map((r) => (
        <li key={r.case_id} className="feed-item" data-verdict={r.verdict}>
          <a href={href(`streams/${sid}/cases/${r.case_id}`)}>
            <div className="feed-top">
              <VerdictBadge v={r.verdict} />
              <span className="feed-time">{when(r.txn_time, r.txn_step)}</span>
              <span className="feed-amt">{fmt.money(r.amount)}</span>
            </div>
            <Accounts from={r.nameOrig} to={r.nameDest} />
            <p className="feed-reason">{r.reason ?? fmt.label(r.claim)}</p>
            <div className="feed-bottom">
              <Confidence value={r.confidence} />
              {r.pattern_types && r.pattern_types.split(",").map((p) => <Badge key={p} tone="amber">{p}</Badge>)}
              <Badge>{r.type}</Badge>
              {hasLabels && r.truth != null && <Badge tone={r.truth ? "rose" : "muted"}>{r.truth ? "labelled fraud" : "labelled legit"}</Badge>}
              {r.decision != null && <Badge tone={r.decision ? "rose" : "teal"}>{r.decision ? "confirmed" : "dismissed"}</Badge>}
            </div>
          </a>
        </li>
      ))}
    </ol>
  );
}

export function Progress({ value, label }: { value: number; label: string }) {
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(value * 100)}>
      <span style={{ inlineSize: `${Math.min(100, value * 100)}%` }} />
    </div>
  );
}
