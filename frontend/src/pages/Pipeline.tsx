import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { Badge, Card, Dot, ErrorNote, Loading, PageHeader, fmt } from "../components/ui";
import { useApi } from "../hooks";

function LogView({ running }: { running: boolean }) {
  const [text, setText] = useState("");
  const offset = useRef(0);
  const pre = useRef<HTMLPreElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    let alive = true;
    let timer = 0;
    const poll = async () => {
      try {
        const r = await api.pipelineLog(offset.current);
        if (!alive) return;
        if (r.offset < offset.current || (offset.current === 0 && r.text)) {
          setText(r.text);
        } else if (r.text) {
          setText((t) => (t + r.text).slice(-400_000));
        }
        offset.current = r.offset;
      } catch {
        /* server restarting: keep polling */
      }
      if (alive) timer = window.setTimeout(poll, running ? 1000 : 4000);
    };
    poll();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [running]);

  useEffect(() => {
    const el = pre.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [text]);

  const lines = text.split(/\r?\n/);
  return (
    <pre
      ref={pre}
      className="log"
      tabIndex={0}
      aria-label="Pipeline log"
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      }}
    >
      {text
        ? lines.map((l, i) => (
            <span key={i} className={l.startsWith("===") ? "log-stage" : /error|traceback|failed/i.test(l) ? "log-err" : undefined}>
              {l}
              {"\n"}
            </span>
          ))
        : "No log yet. Start a run to see it stream here."}
    </pre>
  );
}

export default function Pipeline() {
  const { data, error, loading, reload } = useApi(() => api.pipeline(), [], 2000);
  const [sel, setSel] = useState<string[] | null>(null);
  const [opts, setOpts] = useState({ n_runs: 1, chain: "memory", embedder: "minilm", split: "test" });
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<string>();
  const [err, setErr] = useState<string>();

  if (loading) return <Loading label="Loading pipeline" />;
  if (!data) return <ErrorNote error={error} />;
  const selected = sel ?? data.default_stages;

  const start = async () => {
    setBusy(true);
    setErr(undefined);
    try {
      const r = await api.runPipeline({ stages: selected, ...opts });
      setMsg(`Started: ${r.command}`);
      reload();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Pipeline">
        <p>Every stage of the project, in order, with who built it. Run any subset; the log streams live below.</p>
      </PageHeader>

      <div className="grid">
        <Card title="Stages" actions={data.running ? <Badge tone="violet"><Dot tone="violet" pulse label="running" /> running</Badge> : <Badge tone="muted">idle</Badge>}>
          <ol className="stages">
            {data.stages.map((s) => (
              <li key={s.stage} className="stage" data-status={s.status === "pending" && s.outputs_present ? "done" : s.status}>
                <span className="stage-title">
                  {s.stage}
                  <span className="subtle">{s.owner}</span>
                  {s.status === "running" && <Dot tone="violet" pulse label="running" />}
                </span>
                <span className="stage-meta">
                  <Badge>{s.status === "pending" && s.outputs_present ? "done" : s.status}</Badge>
                  {s.seconds != null && <span>{fmt.secs(s.seconds)}</span>}
                </span>
                <span className="stage-desc">
                  {s.description}
                  {s.error && <span style={{ display: "block", color: "var(--c-rose)" }}>{s.error}</span>}
                </span>
              </li>
            ))}
          </ol>
        </Card>

        <Card title="Start a run">
          <fieldset style={{ border: 0, padding: 0, margin: 0 }} disabled={data.running || busy}>
            <legend className="subtle" style={{ marginBottom: 8 }}>
              Stages
            </legend>
            <div className="check-grid">
              {data.all_stages.map((s) => (
                <label key={s}>
                  <input
                    type="checkbox"
                    checked={selected.includes(s)}
                    onChange={(e) => {
                      const next = e.target.checked ? [...selected, s] : selected.filter((x) => x !== s);
                      setSel(data.all_stages.filter((x) => next.includes(x)));
                    }}
                  />
                  {s}
                </label>
              ))}
            </div>
            <div className="form-grid">
              <label>
                Runs (seeds)
                <input className="input" type="number" min={1} max={10} value={opts.n_runs} onChange={(e) => setOpts({ ...opts, n_runs: Number(e.target.value) || 1 })} />
              </label>
              <label>
                Chain
                <select className="select" value={opts.chain} onChange={(e) => setOpts({ ...opts, chain: e.target.value })}>
                  <option value="memory">In-process mirror</option>
                  <option value="web3">Web3 (Hardhat / Besu)</option>
                </select>
              </label>
              <label>
                Embedder
                <select className="select" value={opts.embedder} onChange={(e) => setOpts({ ...opts, embedder: e.target.value })}>
                  <option value="minilm">MiniLM (semantic)</option>
                  <option value="hashing">Hashing (fast)</option>
                </select>
              </label>
              <label>
                Evaluate on
                <select className="select" value={opts.split} onChange={(e) => setOpts({ ...opts, split: e.target.value })}>
                  <option value="test">Test split</option>
                  <option value="val">Validation split</option>
                </select>
              </label>
            </div>
            <button type="button" className="btn primary" onClick={start} disabled={!selected.length || data.running || busy}>
              {data.running ? "Running…" : `Run ${selected.length} stage${selected.length === 1 ? "" : "s"}`}
            </button>
          </fieldset>
          <ErrorNote error={err} />
          {msg && !err && (
            <p className="subtle" style={{ marginTop: 12 }}>
              {msg}
            </p>
          )}
          <p className="subtle" style={{ marginTop: 12 }}>
            The integrity stage needs a running chain (Hardhat or Besu). The evaluate stage can take several minutes.
          </p>
        </Card>
      </div>

      <div className="grid">
        <Card title="Live log" span={3}>
          <LogView running={data.running} />
        </Card>
      </div>
    </>
  );
}
