import { type DragEvent, useState } from "react";
import { type ColumnMapping, type Field, type UploadInfo, api } from "../../api";
import { Badge, Card, ErrorNote, PageHeader, fmt } from "../../components/ui";
import { useApi } from "../../hooks";
import { href, navigate } from "../../router";

const FIELDS: { key: Field; label: string; help: string; required?: boolean }[] = [
  { key: "timestamp", label: "Date / time", help: "When the transaction happened (any common date format)." },
  { key: "step", label: "Hour step", help: "Or an hour counter (PaySim: step 1 = first hour)." },
  { key: "amount", label: "Amount", help: "Transaction value.", required: true },
  { key: "nameOrig", label: "Sender account", help: "Account the money leaves.", required: true },
  { key: "nameDest", label: "Receiver account", help: "Account the money goes to.", required: true },
  { key: "type", label: "Transaction type", help: "e.g. TRANSFER, CASH_OUT, PAYMENT. Optional." },
  { key: "isFraud", label: "Known fraud label", help: "Optional. Only used to show how alerts matched; never shown to the agents." },
];

const SPEEDS = [
  { v: 1, label: "Presentation · 1 s per hour of data" },
  { v: 0.3, label: "Fast · 0.3 s per hour" },
  { v: 0, label: "As fast as possible" },
];

export default function Upload() {
  const status = useApi(() => api.monitor.status(), []);
  const [info, setInfo] = useState<UploadInfo>();
  const [mapping, setMapping] = useState<ColumnMapping>();
  const [busy, setBusy] = useState<string>();
  const [error, setError] = useState<string>();
  const [drag, setDrag] = useState(false);
  const [name, setName] = useState("");
  const [start, setStart] = useState("");
  const [speed, setSpeed] = useState(0.3);
  const [cap, setCap] = useState(10);

  const accept = (u: UploadInfo) => {
    setInfo(u);
    setMapping(u.guess);
    setName(u.upload_id === "paysim" ? "PaySim replay" : u.file.replace(/^[0-9a-f]{8}_/, "").replace(/\.csv$/i, ""));
    setError(undefined);
  };

  const send = async (file: File | undefined) => {
    if (!file) return;
    setBusy(`Uploading ${file.name} (${(file.size / 1e6).toFixed(1)} MB)`);
    setError(undefined);
    try {
      accept(await api.monitor.upload(file));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(undefined);
    }
  };

  const usePaysim = async () => {
    setBusy("Reading the PaySim file on the server");
    try {
      accept(await api.monitor.usePaysim());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(undefined);
    }
  };

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setDrag(false);
    void send(e.dataTransfer.files[0]);
  };

  const missing = mapping ? (["amount", "nameOrig", "nameDest"] as Field[]).filter((f) => !mapping[f]) : [];
  const noTime = mapping && !mapping.step && !mapping.timestamp;
  const canStart = info && mapping && !missing.length && !noTime && status.data?.models_ready;

  const startStream = async () => {
    if (!info || !mapping) return;
    setBusy("Starting the monitor");
    try {
      const m = { ...mapping };
      if (m.step) m.timestamp = null;
      const s = await api.monitor.createStream({ upload_id: info.upload_id, mapping: m, name, start_time: m.step && start ? start : null, speed, max_cases_per_hour: cap });
      navigate(`streams/${s.id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(undefined);
    }
  };

  const mapped = new Set(Object.values(mapping ?? {}).filter(Boolean) as string[]);

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Upload transactions">
        <p>
          Drop a CSV export of your transactions. FraudScope recognises PaySim and most bank exports automatically; for anything else you pick which column is which. Nothing leaves this
          server.
        </p>
      </PageHeader>

      {status.data && !status.data.models_ready && (
        <p className="error-note" role="alert">
          The detection models are not trained yet. <a href={href("pipeline")}>Run the pipeline</a> on PaySim once, then come back.
        </p>
      )}

      <div className="grid">
        <Card title="1 · Choose data" span={info ? 1 : 3}>
          <label className="dropzone" data-drag={drag || undefined} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}>
            <input type="file" accept=".csv,text/csv" onChange={(e) => void send(e.target.files?.[0])} disabled={!!busy} />
            <svg viewBox="0 0 48 48" aria-hidden="true">
              <path d="M24 32V10M15 19l9-9 9 9M8 30v8h32v-8" />
            </svg>
            <b>{info && info.upload_id !== "paysim" ? info.file.replace(/^[0-9a-f]{8}_/, "") : "Drop a CSV here or click to browse"}</b>
            <span className="subtle">{info ? `${fmt.int(info.rows)} rows · ${info.size_mb} MB` : "Each row is one transaction"}</span>
          </label>
          {status.data?.paysim.present && (
            <button type="button" className="btn wide" disabled={!!busy} onClick={usePaysim}>
              Use the PaySim dataset on the server ({status.data.paysim.size_mb} MB)
            </button>
          )}
          {busy && (
            <p className="loading" role="status">
              <span className="spinner" aria-hidden="true" />
              {busy}…
            </p>
          )}
          <ErrorNote error={error} />
        </Card>

        {info && mapping && (
          <Card title="2 · Match the columns" span={2} actions={info.paysim ? <Badge tone="teal">PaySim recognised</Badge> : <Badge tone="amber">Check the guesses</Badge>}>
            <div className="mapping">
              {FIELDS.map((f) => (
                <label key={f.key} className="map-row">
                  <span>
                    <b>
                      {f.label}
                      {f.required && <span className="req" aria-label="required">*</span>}
                    </b>
                    <small>{f.help}</small>
                  </span>
                  <select className="select" value={mapping[f.key] ?? ""} onChange={(e) => setMapping({ ...mapping, [f.key]: e.target.value || null })}>
                    <option value="">— not in this file —</option>
                    {info.columns.map((c) => (
                      <option key={c} value={c}>
                        {c}
                      </option>
                    ))}
                  </select>
                </label>
              ))}
            </div>
            {missing.length > 0 && <p className="error-note">Still needed: {missing.map((m) => FIELDS.find((f) => f.key === m)?.label).join(", ")}.</p>}
            {noTime && <p className="error-note">Pick either a date/time column or an hour-step column.</p>}
            {info.ignored.length > 0 && (
              <p className="subtle">
                Ignored on purpose: {info.ignored.join(", ")}. Balance columns and the bank's own flag leak the answer, so the team's cleaning drops them.
              </p>
            )}
            <div className="table-wrap sample">
              <table className="table">
                <thead>
                  <tr>
                    {info.columns.map((c) => (
                      <th key={c} data-mapped={mapped.has(c) || undefined} data-ignored={info.ignored.includes(c) || undefined}>
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {info.sample.slice(0, 4).map((r, i) => (
                    <tr key={i}>
                      {info.columns.map((c) => (
                        <td key={c} data-mapped={mapped.has(c) || undefined}>
                          {String(r[c] ?? "")}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        )}
      </div>

      {info && mapping && (
        <div className="grid">
          <Card title="3 · Monitoring settings" span={3}>
            <div className="settings">
              <label className="field">
                <span>Name</span>
                <input className="input" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} />
              </label>
              {mapping.step && (
                <label className="field">
                  <span>First hour starts at (optional)</span>
                  <input className="input" type="datetime-local" value={start} onChange={(e) => setStart(e.target.value)} />
                </label>
              )}
              <label className="field">
                <span>Replay speed</span>
                <select className="select" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                  {SPEEDS.map((s) => (
                    <option key={s.v} value={s.v}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="field">
                <span>Investigations per hour (analyst budget)</span>
                <input className="input" type="number" min={1} max={200} value={cap} onChange={(e) => setCap(Math.max(1, Math.min(200, Number(e.target.value) || 1)))} />
              </label>
              <button type="button" className="btn primary big" disabled={!canStart || !!busy} onClick={startStream}>
                Start monitoring
              </button>
            </div>
            <p className="subtle" style={{ marginBottom: 0 }}>
              The file is replayed in time order, one hour of data at a time, exactly as a live system would see it: nothing from a later hour is used to judge an earlier transaction.
            </p>
          </Card>
        </div>
      )}
    </>
  );
}
