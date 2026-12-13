import { useState } from "react";
import { api } from "../../api";
import { Card, ErrorNote, PageHeader } from "../../components/ui";
import { useApi } from "../../hooks";
import { href, navigate } from "../../router";
import { StatusPill } from "./common";

export function IngestSnippet({ sid }: { sid: string }) {
  const url = `${window.location.origin}/api/monitor/streams/${sid}/transactions`;
  const [tab, setTab] = useState<"curl" | "python">("curl");
  const body = `{"transactions": [
  {"timestamp": "2026-05-01T09:14:00", "type": "TRANSFER", "amount": 181000.0,
   "nameOrig": "C1305486145", "nameDest": "C553264065", "txn_id": "your-own-id-1"}
]}`;
  const code =
    tab === "curl"
      ? `curl -X POST "${url}" \\\n  -H "Content-Type: application/json" \\\n  -d '${body.replace(/\n\s*/g, " ")}'`
      : `import requests\n\nrequests.post(\n    "${url}",\n    json={"transactions": [\n        {"timestamp": "2026-05-01T09:14:00", "type": "TRANSFER", "amount": 181000.0,\n         "nameOrig": "C1305486145", "nameDest": "C553264065", "txn_id": "your-own-id-1"},\n    ]},\n).raise_for_status()`;
  return (
    <div className="snippet">
      <div className="snippet-tabs" role="tablist" aria-label="Example language">
        {(["curl", "python"] as const).map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} className="btn small" onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
        <button type="button" className="btn small" onClick={() => void navigator.clipboard?.writeText(code)}>
          Copy
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
      <p className="subtle">
        Fields: <code>amount</code>, <code>nameOrig</code> (sender), <code>nameDest</code> (receiver), and either <code>timestamp</code> or an hour <code>step</code>. Optional:{" "}
        <code>type</code>, your own <code>txn_id</code> (echoed back on alerts). Send transactions in time order; up to 50,000 per call. Each batch is scored against all earlier activity of
        the same accounts, and flags show up in the live view within seconds.
      </p>
    </div>
  );
}

export default function Connect() {
  const status = useApi(() => api.monitor.status(), [], 5000);
  const [name, setName] = useState("Core banking feed");
  const [cap, setCap] = useState(10);
  const [err, setErr] = useState<string>();
  const [busy, setBusy] = useState(false);
  const live = (status.data?.streams ?? []).filter((s) => s.kind === "live");

  const create = async () => {
    setBusy(true);
    setErr(undefined);
    try {
      const s = await api.monitor.createLive({ name, max_cases_per_hour: cap });
      navigate(`streams/${s.id}`);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Connect a live feed">
        <p>Let your payment system push transactions as they happen. FraudScope checks every batch against the history it has seen and raises explained flags in real time.</p>
      </PageHeader>
      <div className="grid">
        <Card title="Open a live feed">
          <div className="settings column">
            <label className="field">
              <span>Feed name</span>
              <input className="input" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} />
            </label>
            <label className="field">
              <span>Investigations per hour</span>
              <input className="input" type="number" min={1} max={200} value={cap} onChange={(e) => setCap(Math.max(1, Math.min(200, Number(e.target.value) || 1)))} />
            </label>
            <button type="button" className="btn primary" disabled={busy || !status.data?.models_ready} onClick={create}>
              {busy ? "Opening (loading verified memory)…" : "Open feed"}
            </button>
            <ErrorNote error={err ?? (status.data && !status.data.models_ready ? status.data.models_message : undefined)} />
          </div>
        </Card>
        <Card title="Your feeds" span={2}>
          {live.length === 0 ? (
            <p className="subtle">No live feeds yet.</p>
          ) : (
            <ul className="plain-list">
              {live.map((s) => (
                <li key={s.id}>
                  <a href={href(`streams/${s.id}`)}>{s.name}</a> <StatusPill status={s.status} /> <span className="subtle">{s.rows_total.toLocaleString()} received · {s.counts.alerts} alerts</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
      <div className="grid">
        <Card title="How to push transactions" span={3}>
          <IngestSnippet sid={live[0]?.id ?? "<feed-id>"} />
        </Card>
      </div>
    </>
  );
}
