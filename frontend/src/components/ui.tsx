import { type ReactNode, useEffect, useRef } from "react";
import { useCountUp } from "../hooks";

export const fmt = {
  int: (n: number | null | undefined) => (n == null ? "–" : Math.round(n).toLocaleString()),
  pct: (n: number | null | undefined, d = 1) => (n == null ? "–" : `${(n * 100).toFixed(d)}%`),
  num: (n: number | null | undefined, d = 3) => (n == null ? "–" : n.toFixed(d)),
  money: (n: number | null | undefined) =>
    n == null ? "–" : n.toLocaleString(undefined, { style: "currency", currency: "USD", maximumFractionDigits: 0 }),
  secs: (n: number | null | undefined) => (n == null ? "–" : n < 60 ? `${n.toFixed(1)}s` : `${Math.floor(n / 60)}m ${Math.round(n % 60)}s`),
  short: (s: string | null | undefined, n = 10) => (!s ? "–" : s.length > n * 2 + 1 ? `${s.slice(0, n)}…${s.slice(-6)}` : s),
  label: (s: string | null | undefined) => (s ?? "").replaceAll("_", " "),
};

export function PageHeader({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="page-header">
      <p className="eyebrow">{eyebrow}</p>
      <h1 tabIndex={-1}>{title}</h1>
      {children && <div className="page-lede">{children}</div>}
    </header>
  );
}

export function Card({ title, actions, children, className = "", span }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; span?: 1 | 2 | 3 }) {
  return (
    <section className={`card ${className}`} data-span={span}>
      {(title || actions) && (
        <header className="card-head">
          {title && <h2>{title}</h2>}
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({ label, value, format = fmt.int, hint, tone }: { label: string; value: number | null | undefined; format?: (n: number) => string; hint?: ReactNode; tone?: "violet" | "teal" | "rose" | "amber" }) {
  const v = useCountUp(value ?? null);
  return (
    <article className="stat" data-tone={tone}>
      <p className="stat-label">{label}</p>
      <p className="stat-value">{value == null ? "–" : format(v)}</p>
      {hint && <p className="stat-hint">{hint}</p>}
    </article>
  );
}

const STATUS_TONE: Record<string, string> = {
  APPROVED_FOR_ALERT: "rose",
  REJECTED_FALSE_POSITIVE: "teal",
  ESCALATED: "amber",
  INVESTIGATED: "violet",
  done: "teal",
  running: "violet",
  queued: "muted",
  pending: "muted",
  failed: "rose",
  skipped: "amber",
  eligible: "teal",
  superseded: "muted",
  pending_anchor: "amber",
  quarantined: "rose",
  rejected: "rose",
  fraud: "rose",
  legitimate: "teal",
  anomaly: "violet",
  pattern: "amber",
  both: "rose",
};

export function Badge({ children, tone }: { children: ReactNode; tone?: string }) {
  const t = tone ?? (typeof children === "string" ? STATUS_TONE[children] : undefined) ?? "muted";
  return <span className="badge" data-tone={t}>{typeof children === "string" ? fmt.label(children) : children}</span>;
}

export function Dot({ tone = "teal", pulse = false, label }: { tone?: string; pulse?: boolean; label: string }) {
  return <span className="dot" data-tone={tone} data-pulse={pulse || undefined} role="img" aria-label={label} title={label} />;
}

export function ScoreBar({ value, max = 1, tone = "violet", label }: { value: number | null | undefined; max?: number; tone?: string; label?: string }) {
  const pct = value == null ? 0 : Math.max(0, Math.min(1, value / max)) * 100;
  return (
    <span className="scorebar" data-tone={tone} title={label ?? (value == null ? "" : value.toFixed(3))}>
      <span className="scorebar-fill" style={{ inlineSize: `${pct}%` }} />
    </span>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="empty">
      <svg viewBox="0 0 48 48" aria-hidden="true">
        <circle cx="21" cy="21" r="12" />
        <path d="M30 30l10 10" />
      </svg>
      <p className="empty-title">{title}</p>
      {children && <div className="empty-body">{children}</div>}
    </div>
  );
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="loading" role="status">
      <span className="spinner" aria-hidden="true" />
      {label}…
    </div>
  );
}

export function ErrorNote({ error }: { error?: string }) {
  if (!error) return null;
  return (
    <p className="error-note" role="alert">
      {error}
    </p>
  );
}

export function Tabs<T extends string>({ value, options, onChange, label }: { value: T; options: { value: T; label: ReactNode; count?: number }[]; onChange: (v: T) => void; label: string }) {
  return (
    <div className="tabs" role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <label key={o.value} className="tab">
          <input type="radio" name={label} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} />
          <span>
            {o.label}
            {o.count != null && <span className="tab-count">{o.count.toLocaleString()}</span>}
          </span>
        </label>
      ))}
    </div>
  );
}

/** Native modal dialog (focus, Esc, inert page and focus return come from the browser). */
export function Modal({ open, onClose, title, children, wide }: { open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current;
    if (!d) return;
    if (open && !d.open) d.showModal();
    if (!open && d.open) d.close();
  }, [open]);
  return (
    <dialog ref={ref} className="modal" data-wide={wide || undefined} aria-labelledby="modal-title" onClose={onClose}
      // light dismiss: closedby="any" where supported (Esc always works)
      {...({ closedby: "any" } as Record<string, string>)}>
      <header className="modal-head">
        <h1 id="modal-title">{title}</h1>
        <button type="button" className="icon-btn" onClick={() => ref.current?.close()} aria-label="Close" autoFocus>
          ✕
        </button>
      </header>
      <div className="modal-body">{open && children}</div>
    </dialog>
  );
}

export function KeyVals({ items }: { items: [string, ReactNode][] }) {
  return (
    <dl className="kv">
      {items.map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd>{v}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Mono({ children, title }: { children: ReactNode; title?: string }) {
  return <code className="mono" title={title}>{children}</code>;
}
