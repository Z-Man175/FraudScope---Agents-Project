import { useState } from "react";
import { api, type IntegrityReport } from "../api";
import { Badge, Card, Dot, Empty, ErrorNote, Loading, Mono, PageHeader, ScoreBar, Tabs, fmt } from "../components/ui";
import { useApi } from "../hooks";

function Report({ r }: { r: IntegrityReport }) {
  const detected = r.tamper.reduce((a, t) => a + t.detected, 0);
  const tampered = r.tamper.reduce((a, t) => a + t.tampered, 0);
  const passed = r.write_checks.filter((w) => w.passed).length;
  return (
    <>
      <div className="stats">
        <article className="stat" data-tone="teal">
          <p className="stat-label">Tampering detected</p>
          <p className="stat-value">{fmt.pct(detected / Math.max(1, tampered), 0)}</p>
          <p className="stat-hint">
            {detected}/{tampered} edits, {r.tamper.length} attack types
          </p>
        </article>
        <article className="stat">
          <p className="stat-label">Write rules enforced</p>
          <p className="stat-value">
            {passed}/{r.write_checks.length}
          </p>
          <p className="stat-hint">bad writes rejected</p>
        </article>
        <article className="stat" data-tone="amber">
          <p className="stat-label">Cases anchored</p>
          <p className="stat-value">{fmt.int(r.n_cases)}</p>
          <p className="stat-hint">{r.vector_search ?? ""}</p>
        </article>
      </div>
      <div className="grid">
        <Card title="Tampering attacks">
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Attack</th>
                  <th className="num">Tampered</th>
                  <th>Detected</th>
                  <th className="num">False alarms</th>
                </tr>
              </thead>
              <tbody>
                {r.tamper.map((t) => (
                  <tr key={t.kind}>
                    <td>{fmt.label(t.kind)}</td>
                    <td className="num">{t.tampered}</td>
                    <td>
                      <ScoreBar value={t.detection_rate} tone={t.detection_rate === 1 ? "teal" : "rose"} /> <span className="subtle">{fmt.pct(t.detection_rate, 0)}</span>
                    </td>
                    <td className="num">{t.false_alarms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Write-path checks">
          <ul className="list">
            {r.write_checks.map((w) => (
              <li key={w.check} style={{ ["--tone" as string]: w.passed ? "var(--c-teal)" : "var(--c-rose)" }}>
                <b>{w.check}</b>
                <div className="subtle">
                  expected {w.expected} · observed <Mono>{w.observed}</Mono>
                </div>
              </li>
            ))}
          </ul>
        </Card>
      </div>
      {r.overhead && (
        <div className="grid">
          <Card title="Overhead of anchoring" span={3}>
            <dl className="kv">
              {Object.entries(r.overhead).map(([k, v]) => (
                <div key={k}>
                  <dt>{fmt.label(k)}</dt>
                  <dd>{typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : v.toFixed(2)) : String(v)}</dd>
                </div>
              ))}
            </dl>
          </Card>
        </div>
      )}
    </>
  );
}

export default function Integrity() {
  const { data, error, loading } = useApi(() => api.integrity(), [], 10000);
  // the re-check only makes sense when the stored memory can be compared with a chain it was anchored on
  const mem = useApi(() => api.memory({ limit: 1 }), [], 15000);
  const canCheck = Boolean(mem.data && mem.data.available && mem.data.verified_against_chain);
  const [which, setWhich] = useState<string>("");
  const [check, setCheck] = useState<{ ok: boolean; checked: number; ms: number; tampered: unknown[]; missing_on_chain: unknown[]; deleted_from_storage: unknown[] }>();
  const [checkErr, setCheckErr] = useState<string>();
  const [busy, setBusy] = useState(false);

  if (loading) return <Loading />;
  if (!data) return <ErrorNote error={error} />;
  const reportKeys = Object.keys(data.reports);
  const cur = which || reportKeys[0];

  const runCheck = async () => {
    setBusy(true);
    setCheckErr(undefined);
    try {
      setCheck(await api.integrityCheck());
    } catch (e) {
      setCheckErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader eyebrow="Trust" title="Chain integrity">
        <p>
          Each memory version's hash is anchored in the <Mono>FraudMemoryRegistry</Mono> contract on a permissioned chain
          (Hardhat for development, a 4-validator Besu QBFT network for the real test). Any edit, flip or deletion in the
          database no longer matches the chain.
        </p>
      </PageHeader>
      <div className="grid">
        <Card title="Chain nodes">
          {data.networks.map((n) => (
            <div key={n.rpc} className="hint">
              <div className="hint-head">
                <span style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <Dot tone={n.online ? "teal" : "rose"} pulse={n.online} label={n.online ? "online" : "offline"} />
                  <b>{n.rpc}</b>
                </span>
                <Badge tone={n.online ? "teal" : "muted"}>{n.online ? "online" : "offline"}</Badge>
              </div>
              {n.online ? (
                <p className="subtle" style={{ margin: 0 }}>
                  block {fmt.int(n.block)} · chain id {n.chain_id} · {n.client}
                </p>
              ) : (
                <p className="subtle" style={{ margin: 0 }}>
                  Start Hardhat (<Mono>npx hardhat node</Mono>) or Besu (<Mono>besu/start_network.ps1</Mono>).
                </p>
              )}
            </div>
          ))}
          {Object.entries(data.deployments).map(([net, d]) => (
            <p key={net} className="subtle" style={{ margin: "10px 0 0" }}>
              {net}: <Mono>{fmt.short(d.address, 10)}</Mono> (chain {d.chainId})
            </p>
          ))}
        </Card>
        {canCheck && <Card title="Re-check memory now">
          <p className="muted" style={{ marginTop: 0 }}>
            Recompute every record's commitment and compare it with the chain.
          </p>
          <button type="button" className="btn primary" onClick={runCheck} disabled={busy}>
            {busy ? "Checking…" : "Run integrity check"}
          </button>
          <div style={{ marginTop: 12 }}>
            <ErrorNote error={checkErr} />
            {check && (
              <p className="note" data-tone={check.ok ? "teal" : undefined}>
                {check.ok ? "✓ All records match the chain." : "✗ Mismatches found."} {check.checked} checked in {check.ms} ms · {check.tampered.length} tampered ·{" "}
                {check.missing_on_chain.length} missing on chain · {check.deleted_from_storage.length} deleted
              </p>
            )}
          </div>
        </Card>}
      </div>

      <div className="toolbar" style={{ marginTop: 24 }}>
        <h2 style={{ fontSize: 18 }}>Integrity evaluation</h2>
        <span className="spacer" />
        {reportKeys.length > 1 && <Tabs label="Network" value={cur} onChange={setWhich} options={reportKeys.map((k) => ({ value: k, label: k === "besu" ? "Besu QBFT" : "Hardhat" }))} />}
      </div>
      {cur ? (
        <Report r={data.reports[cur]} />
      ) : (
        <Card>
          <Empty title="No integrity report">Run the integrity stage with a chain running.</Empty>
        </Card>
      )}
    </>
  );
}
