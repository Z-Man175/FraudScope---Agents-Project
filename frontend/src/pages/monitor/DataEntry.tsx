import { type FormEvent, useState } from "react";
import { type EntryResult, type StreamSummary, api } from "../../api";
import { Badge, Card, ErrorNote, KeyVals, PageHeader, fmt } from "../../components/ui";
import { useApi } from "../../hooks";
import { href } from "../../router";
import { CaseBody } from "../CaseDetail";
import { Accounts, Confidence, VerdictBadge, when } from "./common";

const TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"];

interface Form {
  amount: string;
  nameOrig: string;
  nameDest: string;
  type: string;
  step: string;
  timestamp: string;
}

const EMPTY: Form = { amount: "", nameOrig: "", nameDest: "", type: "TRANSFER", step: "", timestamp: "" };

const HEADLINE = {
  alert: "Looks like fraud",
  review: "Needs a human look",
  cleared: "Looks legitimate",
} as const;

export default function DataEntry() {
  const status = useApi(() => api.monitor.status(), []);
  const runs = (status.data?.streams ?? []).filter((s) => s.loaded && s.rows_seen > 0);
  const [sid, setSid] = useState<string>("");
  const [form, setForm] = useState<Form>(EMPTY);
  const [exclude, setExclude] = useState<string | null>(null);
  const [exampleLabel, setExampleLabel] = useState<number | null>(null);
  const [busy, setBusy] = useState<string>();
  const [err, setErr] = useState<string>();
  const [result, setResult] = useState<EntryResult>();
  const run: StreamSummary | undefined = runs.find((r) => r.id === sid);
  const calendar = !!run?.start_time;

  const edit = (k: keyof Form, v: string) => {
    setForm({ ...form, [k]: v });
    setExclude(null); // no longer the exact example transaction
    setExampleLabel(null);
  };

  const fill = async (kind: "fraud" | "normal") => {
    if (!sid) return;
    setBusy("Picking a transaction from the run");
    setErr(undefined);
    try {
      const ex = await api.monitor.entryExample(sid, kind);
      setForm({ amount: String(ex.amount), nameOrig: ex.nameOrig, nameDest: ex.nameDest, type: ex.type, step: String(ex.step), timestamp: ex.timestamp ? ex.timestamp.slice(0, 16) : "" });
      setExclude(ex.txn_id);
      setExampleLabel(ex.label ?? null);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(undefined);
    }
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy("The agents are looking at it");
    setErr(undefined);
    try {
      const res = await api.monitor.entry({
        amount: Number(form.amount),
        nameOrig: form.nameOrig.trim(),
        nameDest: form.nameDest.trim(),
        type: form.type || null,
        ...(calendar && form.timestamp ? { timestamp: form.timestamp } : form.step ? { step: Number(form.step) } : {}),
        stream_id: sid || null,
        exclude_txn_id: exclude,
      });
      setResult(res);
      requestAnimationFrame(() => document.getElementById("entry-result")?.scrollIntoView({ behavior: "smooth", block: "start" }));
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(undefined);
    }
  };

  const step = Number(form.step);
  return (
    <>
      <PageHeader eyebrow="Monitor" title="Data entry">
        <p>
          Type in a single transaction and FraudScope tells you what it is. It goes through exactly the same team pipeline as uploaded data: features, anomaly models, pattern
          detectors, ranking, then the investigator and reviewer with verified memory.
        </p>
      </PageHeader>
      {status.data && !status.data.models_ready && <p className="error-note">{status.data.models_message}</p>}

      <div className="grid">
        <Card title="Transaction" span={2}>
          <form className="entry-form" onSubmit={submit}>
            <label className="field wide">
              <span>Compare with the history of</span>
              <select className="select" value={sid} onChange={(e) => { setSid(e.target.value); setExclude(null); setExampleLabel(null); }}>
                <option value="">Nobody: treat both accounts as new</option>
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name} ({fmt.int(r.rows_seen)} transactions so far)
                  </option>
                ))}
              </select>
              <small>Features such as "how often has this sender paid this receiver" come from the accounts' earlier transactions in that run.</small>
            </label>
            {sid && (
              <div className="entry-examples">
                <span className="subtle">Try a real one from this run:</span>
                <button type="button" className="btn small" disabled={!!busy || !run?.has_labels} onClick={() => fill("fraud")} title={run?.has_labels ? "" : "This run has no fraud labels"}>
                  A known fraud
                </button>
                <button type="button" className="btn small" disabled={!!busy} onClick={() => fill("normal")}>
                  A normal transfer
                </button>
              </div>
            )}
            <label className="field">
              <span>
                Amount<span className="req">*</span>
              </span>
              <input className="input" type="number" min={0} step="0.01" required value={form.amount} onChange={(e) => edit("amount", e.target.value)} placeholder="181000" />
            </label>
            <label className="field">
              <span>Type</span>
              <select className="select" value={form.type} onChange={(e) => edit("type", e.target.value)}>
                {TYPES.map((t) => (
                  <option key={t} value={t}>
                    {fmt.label(t)}
                  </option>
                ))}
                {!TYPES.includes(form.type) && form.type && <option value={form.type}>{form.type}</option>}
              </select>
            </label>
            <label className="field">
              <span>
                Sender account<span className="req">*</span>
              </span>
              <input className="input mono" required maxLength={64} value={form.nameOrig} onChange={(e) => edit("nameOrig", e.target.value)} placeholder="C1305486145" />
            </label>
            <label className="field">
              <span>
                Receiver account<span className="req">*</span>
              </span>
              <input className="input mono" required maxLength={64} value={form.nameDest} onChange={(e) => edit("nameDest", e.target.value)} placeholder="C553264065" />
            </label>
            {calendar ? (
              <label className="field">
                <span>When</span>
                <input className="input" type="datetime-local" value={form.timestamp} onChange={(e) => edit("timestamp", e.target.value)} />
                <small>Empty = the run's current time.</small>
              </label>
            ) : (
              <label className="field">
                <span>Hour step</span>
                <input className="input" type="number" min={0} max={89999} value={form.step} onChange={(e) => edit("step", e.target.value)} placeholder={run?.current_step != null ? String(run.current_step) : "1"} />
                <small>{form.step ? when(null, step) : sid ? "Empty = the run's current hour." : "PaySim: step 1 = first hour."}</small>
              </label>
            )}
            <div className="entry-actions">
              <button type="submit" className="btn primary big" disabled={!!busy || !status.data?.models_ready}>
                What is it?
              </button>
              <button type="button" className="btn" onClick={() => { setForm(EMPTY); setExclude(null); setExampleLabel(null); setResult(undefined); }}>
                Clear
              </button>
            </div>
          </form>
          {busy && (
            <p className="loading" role="status">
              <span className="spinner" aria-hidden="true" />
              {busy}…
            </p>
          )}
          <ErrorNote error={err} />
        </Card>
        <Card title="How it is judged">
          <ol className="entry-steps">
            <li>
              <b>Features</b> from the accounts' earlier activity <span className="subtle">(Ziad)</span>
            </li>
            <li>
              <b>Anomaly models</b>: gradient boosting + isolation forest <span className="subtle">(Ziad)</span>
            </li>
            <li>
              <b>Pattern detectors</b>: bursts, repeated recipients, chains <span className="subtle">(Youssef)</span>
            </li>
            <li>
              <b>Ranking</b> blend chosen on validation <span className="subtle">(Ziad)</span>
            </li>
            <li>
              <b>Investigator</b> gathers evidence <span className="subtle">(Rina)</span>
            </li>
            <li>
              <b>Reviewer</b> challenges the claim <span className="subtle">(Freedy)</span>
            </li>
            <li>
              <b>Verified memory</b> of confirmed cases <span className="subtle">(Jana)</span>
            </li>
          </ol>
        </Card>
      </div>

      {result && <EntryVerdict r={result} label={exampleLabel} />}
    </>
  );
}

function EntryVerdict({ r, label }: { r: EntryResult; label: number | null }) {
  const c = r.record.case;
  const s = r.scores;
  const more = Math.round(s.combined_anomaly_score * 100);
  return (
    <section id="entry-result" className="entry-result">
      <div className="grid">
        <Card title="What it is" span={2} className="alert-summary">
          <div className="alert-top">
            <div className="entry-headline" data-verdict={r.verdict}>
              <VerdictBadge v={r.verdict} />
              <b>{HEADLINE[r.verdict]}</b>
            </div>
            <Confidence value={c.confidence} big />
          </div>
          <p className="alert-claim">{c.evidence_for?.[0] ?? fmt.label(c.claim)}</p>
          {c.evidence_against?.length ? <p className="subtle">Against: {c.evidence_against[0]}</p> : null}
          <KeyVals
            items={[
              ["Transaction", `${fmt.money(r.transaction.amount)} ${fmt.label(r.transaction.type).toLowerCase()}`],
              ["Accounts", <Accounts key="a" from={r.transaction.nameOrig} to={r.transaction.nameDest} />],
              ["When", when(r.time, r.transaction.step)],
              ["Compared with", r.context.stream ? `${r.context.stream}: sender ${r.context.sender_history} earlier transactions, receiver ${r.context.receiver_history}` : "no history (new accounts)"],
              ["Reviewer", `${fmt.label(r.record.reviewer_verdict ?? "–")} · ${r.record.status ? fmt.label(r.record.status).toLowerCase() : ""}`],
              ["Checked in", `${r.seconds.toFixed(2)} s`],
            ]}
          />
          {label != null && (
            <p className="entry-truth">
              This example is labelled <Badge tone={label ? "rose" : "teal"}>{label ? "fraud" : "legitimate"}</Badge> in the data. The agents never see that label.
            </p>
          )}
        </Card>
        <Card title="Why: the scores">
          <div className="entry-scores">
            <ScoreLine label="Gradient boosting fraud probability" value={s.gb_probability} note={s.setup_a_flag ? `above the Setup A threshold (${s.gb_threshold.toFixed(2)})` : `below the Setup A threshold (${s.gb_threshold.toFixed(2)})`} />
            <ScoreLine label="Anomaly score" value={s.combined_anomaly_score} note={`more unusual than ${more}% of the ${fmt.int(s.validation_rows)} validation-period transactions`} />
            <ScoreLine label="Pattern score" value={s.pattern_score} note={r.patterns.length ? `${r.patterns.length} pattern event(s)` : "no multi-transaction pattern"} />
            <ScoreLine label="Ranking score" value={s.ranking_score} note={`${s.alpha.toFixed(2)} × anomaly + ${(1 - s.alpha).toFixed(2)} × pattern`} />
          </div>
          {r.patterns.map((p, i) => (
            <p key={i} className="entry-pattern">
              <Badge tone="amber">{p.type}</Badge> {p.reason}
            </p>
          ))}
        </Card>
      </div>
      <h2 className="section-title">The agents' investigation</h2>
      <CaseBody record={r.record} explanation={r.explanation} />
      <p className="subtle" style={{ marginTop: 18 }}>
        Want to keep watching these accounts? <a href={href("connect")}>Open a live feed</a> and push their transactions as they happen.
      </p>
    </section>
  );
}

function ScoreLine({ label, value, note }: { label: string; value: number; note: string }) {
  return (
    <div className="score-line">
      <div>
        <span>{label}</span>
        <b>{value.toFixed(3)}</b>
      </div>
      <span className="confidence-meter wide" aria-hidden="true">
        <span style={{ inlineSize: `${Math.round(Math.max(0, Math.min(1, value)) * 100)}%` }} />
      </span>
      <small>{note}</small>
    </div>
  );
}
