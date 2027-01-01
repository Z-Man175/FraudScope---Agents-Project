// Small dependency-free SVG charts. Colors come from CSS custom properties (see styles/base.css).

export const SERIES_COLORS: Record<string, string> = {
  A: "var(--c-blue)",
  B: "var(--c-amber)",
  C: "var(--c-teal)",
  D_memory_off: "var(--c-slate)",
  D: "var(--c-violet)",
};

export function GroupedBars({ groups, series, height = 240, max = 1, format = (v: number) => v.toFixed(2) }: {
  groups: { label: string; values: Record<string, number | null> }[];
  series: { key: string; label: string; color: string }[];
  height?: number;
  max?: number;
  format?: (v: number) => string;
}) {
  const W = 640;
  const H = height;
  const pad = { l: 36, r: 8, t: 14, b: 30 };
  const gw = (W - pad.l - pad.r) / Math.max(1, groups.length);
  const bw = Math.min(26, (gw - 18) / Math.max(1, series.length));
  const y = (v: number) => pad.t + (H - pad.t - pad.b) * (1 - Math.min(v, max) / max);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => t * max);
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Bar chart: ${groups.map((g) => g.label).join(", ")} by ${series.map((s) => s.label).join(", ")}`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={pad.l - 6} y={y(t) + 4} className="axis" textAnchor="end">
              {format(t)}
            </text>
          </g>
        ))}
        {groups.map((g, gi) => {
          const x0 = pad.l + gi * gw + (gw - bw * series.length) / 2;
          return (
            <g key={g.label}>
              {series.map((s, si) => {
                const v = g.values[s.key];
                if (v == null) return null;
                const top = y(v);
                return (
                  <rect key={s.key} className="bar" x={x0 + si * bw + 1} y={top} width={bw - 2} height={H - pad.b - top} rx={4} fill={s.color} style={{ animationDelay: `${(gi * series.length + si) * 35}ms` }}>
                    <title>{`${s.label} · ${g.label}: ${format(v)}`}</title>
                  </rect>
                );
              })}
              <text x={pad.l + gi * gw + gw / 2} y={H - 10} className="axis" textAnchor="middle">
                {g.label}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption className="legend">
        {series.map((s) => (
          <span key={s.key}>
            <i style={{ background: s.color }} />
            {s.label}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export function Donut({ parts, size = 150, label }: { parts: { label: string; value: number; color: string }[]; size?: number; label: string }) {
  const total = parts.reduce((a, p) => a + p.value, 0) || 1;
  const r = 52;
  const c = 2 * Math.PI * r;
  let acc = 0;
  return (
    <figure className="donut">
      <svg viewBox="0 0 140 140" width={size} height={size} role="img" aria-label={`${label}: ${parts.map((p) => `${p.label} ${p.value}`).join(", ")}`}>
        <circle cx="70" cy="70" r={r} className="donut-track" />
        {parts.map((p) => {
          const len = (p.value / total) * c;
          const el = (
            <circle key={p.label} cx="70" cy="70" r={r} fill="none" stroke={p.color} strokeWidth="16" strokeDasharray={`${len} ${c - len}`} strokeDashoffset={-acc} transform="rotate(-90 70 70)" className="donut-seg">
              <title>{`${p.label}: ${p.value}`}</title>
            </circle>
          );
          acc += len;
          return el;
        })}
        <text x="70" y="68" textAnchor="middle" className="donut-total">
          {total.toLocaleString()}
        </text>
        <text x="70" y="86" textAnchor="middle" className="donut-caption">
          {label}
        </text>
      </svg>
      <figcaption className="legend legend-col">
        {parts.map((p) => (
          <span key={p.label}>
            <i style={{ background: p.color }} />
            {p.label} <b>{p.value.toLocaleString()}</b>
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

/** Horizontal funnel: each stage a bar proportional to the first. */
export function Funnel({ stages }: { stages: { label: string; value: number; note?: string }[] }) {
  const top = Math.max(1, stages[0]?.value ?? 1);
  return (
    <ol className="funnel">
      {stages.map((s, i) => {
        const pct = Math.max(2.5, Math.sqrt(s.value / top) * 100); // sqrt scale: later stages stay visible
        return (
          <li key={s.label} style={{ ["--w" as string]: `${pct}%`, ["--i" as string]: i }}>
            <span className="funnel-bar" />
            <span className="funnel-label">{s.label}</span>
            <span className="funnel-value">{s.value.toLocaleString()}</span>
            {s.note && <span className="funnel-note">{s.note}</span>}
          </li>
        );
      })}
    </ol>
  );
}

/** Account flow for a pattern event: A -> B -> C. */
export function AccountFlow({ accounts, steps }: { accounts: string[]; steps?: number[] }) {
  const shown = accounts.slice(0, 6);
  return (
    <div className="flow" aria-label={`Money flow: ${shown.join(" to ")}`}>
      {shown.map((a, i) => (
        <span className="flow-item" key={`${a}-${i}`}>
          <span className="flow-node" title={a}>
            {a.length > 16 ? `…${a.slice(-12)}` : a}
          </span>
          {i < shown.length - 1 && (
            <span className="flow-edge" aria-hidden="true">
              {steps?.[i] != null && <small>t{steps[i]}</small>}
              <svg viewBox="0 0 40 10">
                <path d="M0 5h34" />
                <path d="M30 1l6 4-6 4" />
              </svg>
            </span>
          )}
        </span>
      ))}
      {accounts.length > shown.length && <span className="flow-more">+{accounts.length - shown.length}</span>}
    </div>
  );
}

export function Sparkline({ values, width = 120, height = 32 }: { values: number[]; width?: number; height?: number }) {
  if (values.length < 2) return null;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = max - min || 1;
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * width},${height - 3 - ((v - min) / span) * (height - 6)}`).join(" ");
  return (
    <svg className="spark" viewBox={`0 0 ${width} ${height}`} width={width} height={height} aria-hidden="true">
      <polyline points={pts} />
    </svg>
  );
}

/** Horizontal bars, one per item: readable at any card width. */
export function HBars({ items, format = (v: number) => v.toFixed(2), max }: { items: { label: string; value: number | null; color: string }[]; format?: (v: number) => string; max?: number }) {
  const top = max ?? Math.max(1e-9, ...items.map((i) => i.value ?? 0));
  return (
    <ul className="hbars">
      {items.map((it, i) => (
        <li key={it.label} style={{ ["--w" as string]: `${((it.value ?? 0) / top) * 100}%`, ["--c" as string]: it.color, ["--i" as string]: i }}>
          <span className="hbars-label">{it.label}</span>
          <span className="hbars-value">{it.value == null ? "–" : format(it.value)}</span>
          <span className="hbars-track">
            <span className="hbars-fill" />
          </span>
        </li>
      ))}
    </ul>
  );
}
