import { api } from "../../api";
import { Card, ErrorNote, Loading, fmt } from "../../components/ui";
import { useApi } from "../../hooks";
import { href } from "../../router";
import { Progress, StatusPill, isActive, streamClock } from "./common";

const STEPS = [
  { t: "Upload or connect", d: "Any transaction export (CSV) or a live push from your systems. Columns are mapped once; balances and bank flags are dropped." },
  { t: "Score every hour", d: "Trained anomaly models and multi-transaction pattern detectors score each new transaction as its hour closes." },
  { t: "Agents investigate", d: "The highest-risk ones go to an investigator agent and an independent reviewer, backed by blockchain-verified case memory." },
  { t: "You decide", d: "Each flag comes with when, which accounts, why and how confident. Your confirmations become verified memory for the next case." },
];

export default function MonitorHome() {
  const { data, error, loading } = useApi(() => api.monitor.status(), [], 3000);
  const streams = data?.streams ?? [];
  const active = streams.filter(isActive);

  return (
    <>
      <section className="hero monitor-hero">
        <div>
          <p className="eyebrow">Transaction monitoring</p>
          <h1 tabIndex={-1} className="hero-title">
            Watch every transaction.
            <br />
            Explain every flag.
          </h1>
          <p className="page-lede">
            Upload your organisation's transactions or stream them in. FraudScope checks them hour by hour and tells you which records look like fraud, when it happened, which accounts are
            involved, why, and how confident it is.
          </p>
          <div className="hero-actions">
            <a className="btn primary" href={href("upload")}>
              Upload transactions
            </a>
            <a className="btn" href={href("connect")}>
              Connect a live feed
            </a>
          </div>
        </div>
        <ol className="how">
          {STEPS.map((s, i) => (
            <li key={s.t}>
              <span className="how-n">{String(i + 1).padStart(2, "0")}</span>
              <div>
                <b>{s.t}</b>
                <p>{s.d}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <ErrorNote error={error} />
      {loading ? (
        <Loading />
      ) : (
        data && (
          <>
            <div className="readiness">
              <div className="ready-item" data-ok={data.models_ready}>
                <b>Detection models</b>
                {data.models_ready ? (
                  <span>
                    Trained by the pipeline · anomaly blend w={data.scoring?.blend_w.toFixed(2)}, ranking alpha={data.scoring?.alpha.toFixed(2)} (chosen on validation)
                  </span>
                ) : (
                  <span>
                    Not trained yet. <a href={href("pipeline")}>Run the pipeline</a> once on PaySim to train them.
                  </span>
                )}
              </div>
              <div className="ready-item" data-ok={data.memory.state === "ready"}>
                <b>Verified memory</b>
                <span>
                  {data.memory.state === "ready"
                    ? `${fmt.int(data.memory.counts.eligible ?? 0)} confirmed cases · anchored on ${fmt.label(data.memory.chain)}`
                    : data.memory.state === "unavailable"
                      ? `Unavailable: ${data.memory.detail}`
                      : `${fmt.label(data.memory.state)}… ${data.memory.detail}`}
                </span>
              </div>
              <div className="ready-item" data-ok={data.paysim.present}>
                <b>PaySim sample</b>
                <span>{data.paysim.present ? `Available on the server (${data.paysim.size_mb} MB), ready to replay` : "Not on the server; upload your own CSV"}</span>
              </div>
            </div>

            {active.length > 0 && (
              <Card title="Monitoring now">
                <div className="stream-list">
                  {active.map((s) => (
                    <StreamTile key={s.id} id={s.id} s={s} />
                  ))}
                </div>
              </Card>
            )}
            <div className="grid" style={{ marginTop: 18 }}>
              <Card title="All monitoring runs" span={3}>
                {streams.length === 0 ? (
                  <p className="subtle">
                    Nothing monitored yet. <a href={href("upload")}>Upload a file</a> to start.
                  </p>
                ) : (
                  <div className="stream-list">
                    {streams
                      .filter((s) => !isActive(s))
                      .map((s) => (
                        <StreamTile key={s.id} id={s.id} s={s} />
                      ))}
                  </div>
                )}
              </Card>
            </div>
          </>
        )
      )}
    </>
  );
}

function StreamTile({ id, s }: { id: string; s: import("../../api").StreamSummary }) {
  return (
    <a className="stream-tile" href={href(`streams/${id}`)}>
      <div className="stream-tile-head">
        <b>{s.name}</b>
        <StatusPill status={s.status} />
      </div>
      <p className="subtle">
        {s.kind === "live" ? "Live feed (API)" : s.source_file} · {fmt.int(s.rows_total)} transactions
      </p>
      {s.kind === "replay" && <Progress value={s.progress} label={`${s.name} progress`} />}
      <div className="stream-tile-nums">
        <span>
          <b className="tone-rose">{fmt.int(s.counts.alerts)}</b> alerts
        </span>
        <span>
          <b className="tone-amber">{fmt.int(s.counts.review)}</b> to review
        </span>
        <span>
          <b>{fmt.int(s.rows_seen)}</b> checked
        </span>
        <span className="subtle">{s.status === "preparing" ? s.phase : `data time ${streamClock(s)}`}</span>
      </div>
    </a>
  );
}
