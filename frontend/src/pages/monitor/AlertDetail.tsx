import { useState } from "react";
import { api } from "../../api";
import { Badge, Card, ErrorNote, KeyVals, Loading, fmt } from "../../components/ui";
import { useApi } from "../../hooks";
import { href } from "../../router";
import { CaseBody } from "../CaseDetail";
import { Accounts, Confidence, VerdictBadge, when } from "./common";

export default function AlertDetail({ sid, caseId }: { sid: string; caseId: string }) {
  const { data, error, loading, reload } = useApi(() => api.monitor.case(sid, caseId), [sid, caseId]);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string>();

  if (loading) return <Loading />;
  if (!data) return <ErrorNote error={error ?? "Case not found"} />;
  const e = data.entry;
  const d = data.decision;

  const decide = async (label: 0 | 1) => {
    setBusy(true);
    setErr(undefined);
    try {
      await api.monitor.decide(sid, caseId, label, note);
      setNote("");
      reload();
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <header className="page-header">
        <p className="eyebrow">
          <a href={href("")}>Monitor</a> / <a href={href(`streams/${sid}`)}>{data.stream.name}</a> / <a href={href(`streams/${sid}/alerts`)}>Flagged records</a>
        </p>
        <h1 tabIndex={-1}>{fmt.money(e.amount)} {fmt.label(e.type).toLowerCase()}</h1>
      </header>

      <div className="grid">
        <Card title="What was flagged" span={2} className="alert-summary">
          <div className="alert-top">
            <VerdictBadge v={e.verdict} />
            <Confidence value={e.confidence} big />
          </div>
          <p className="alert-claim">{(e.evidence_for ?? [])[0] ?? fmt.label(e.claim)}</p>
          <KeyVals
            items={[
              ["Happened", when(e.txn_time, e.txn_step)],
              ["Flagged", `${when(e.flagged_at, e.flagged_step)} (the hourly batch that flagged it; later than the transaction when a multi-transaction pattern completed afterwards)`],
              ["Accounts", <Accounts key="a" from={e.nameOrig} to={e.nameDest} />],
              ["Transaction", e.external_id ?? e.txn_id],
              ["Why it was picked", e.source === "both" ? "Unusual on its own and part of a suspicious pattern" : e.source === "pattern" ? "Part of a suspicious multi-transaction pattern" : "Unusual compared with how these accounts normally behave"],
              ["Patterns", e.pattern_types ? e.pattern_types.split(",").map((p) => fmt.label(p)).join(", ") : "none"],
              ["Similar past cases", e.memory_hints ? `${e.memory_hints} verified case(s) consulted` : "none matched"],
              ...(data.stream.has_labels && e.truth != null ? ([["Label in the file", e.truth ? "fraud" : "legitimate"]] as [string, string][]) : []),
            ]}
          />
        </Card>

        <Card title="Your decision" className="decision-card">
          {d ? (
            <div className="decision-done">
              <Badge tone={d.label ? "rose" : "teal"}>{d.label ? "Confirmed fraud" : "Marked legitimate"}</Badge>
              <p className="subtle">
                {d.decided_at.replace("T", " ").slice(0, 16)} UTC{d.note ? ` · “${d.note}”` : ""}
              </p>
              <p>
                {d.memory === "eligible" || d.memory === "anchored"
                  ? `Written to verified memory (version ${d.version}) and anchored, so the agents can cite it in similar future cases.`
                  : d.memory === "unavailable"
                    ? "Saved. Verified memory was unavailable, so it was not added to memory."
                    : `Saved, but memory did not accept it: ${d.reasons.join("; ") || d.memory}.`}
              </p>
              <p className="subtle">Changed your mind? Decide again below: memory keeps the old version for the audit trail.</p>
            </div>
          ) : (
            <p className="subtle">Confirm or dismiss this flag. Your decision becomes a verified case the agents can learn from.</p>
          )}
          <label className="field">
            <span>Note (optional)</span>
            <textarea className="input" rows={2} maxLength={2000} value={note} onChange={(x) => setNote(x.target.value)} placeholder="e.g. customer confirmed the transfer" />
          </label>
          <div className="decision-btns">
            <button type="button" className="btn danger" disabled={busy || d?.label === 1} onClick={() => decide(1)}>
              Confirm fraud
            </button>
            <button type="button" className="btn" disabled={busy || d?.label === 0} onClick={() => decide(0)}>
              Mark legitimate
            </button>
          </div>
          <ErrorNote error={err} />
        </Card>
      </div>

      <h2 className="section-title">The agents' investigation</h2>
      <CaseBody record={e.record} explanation={data.explanation} />
    </>
  );
}
