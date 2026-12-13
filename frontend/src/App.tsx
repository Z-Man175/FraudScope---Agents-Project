import type { ReactNode } from "react";
import { api } from "./api";
import { Dot } from "./components/ui";
import { useApi } from "./hooks";
import { href, useRoute } from "./router";
import Overview from "./pages/Overview";
import Pipeline from "./pages/Pipeline";
import Candidates from "./pages/Candidates";
import Cases from "./pages/Cases";
import CaseDetail from "./pages/CaseDetail";
import Patterns from "./pages/Patterns";
import Memory from "./pages/Memory";
import Integrity from "./pages/Integrity";
import Evaluation from "./pages/Evaluation";
import MonitorHome from "./pages/monitor/MonitorHome";
import Upload from "./pages/monitor/Upload";
import Connect from "./pages/monitor/Connect";
import StreamView from "./pages/monitor/StreamView";
import Alerts from "./pages/monitor/Alerts";
import AlertDetail from "./pages/monitor/AlertDetail";
import DataEntry from "./pages/monitor/DataEntry";

const I = (d: string) => (
  <svg viewBox="0 0 24 24" aria-hidden="true">
    <path d={d} />
  </svg>
);

const NAV: { path: string; label: string; icon: ReactNode; group: string; also?: string[] }[] = [
  { path: "", label: "Monitoring", icon: I("M3 12h4l3-8 4 16 3-8h4"), group: "Monitor", also: ["streams"] },
  { path: "upload", label: "Upload data", icon: I("M12 16V4M7 9l5-5 5 5M4 15v5h16v-5"), group: "Monitor" },
  { path: "entry", label: "Data entry", icon: I("M4 20h4L19 9l-4-4L4 16zM13 7l4 4"), group: "Monitor" },
  { path: "connect", label: "Live feed API", icon: I("M9 15l6-6M10 6l1-1a4 4 0 016 6l-1 1M14 18l-1 1a4 4 0 01-6-6l1-1"), group: "Monitor" },
  { path: "research", label: "Overview", icon: I("M3 12l9-8 9 8M5 10v10h5v-6h4v6h5V10"), group: "Research" },
  { path: "pipeline", label: "Pipeline", icon: I("M4 6h6v4H4zM14 14h6v4h-6zM10 8h4a2 2 0 012 2v4"), group: "Research" },
  { path: "candidates", label: "Candidates", icon: I("M4 6h16M4 12h10M4 18h6M18 15l3 3-3 3"), group: "Research" },
  { path: "cases", label: "Cases", icon: I("M5 4h10l4 4v12H5zM14 4v5h5M8 13h8M8 17h5"), group: "Research" },
  { path: "patterns", label: "Patterns", icon: I("M5 5h3v3H5zM16 5h3v3h-3zM10.5 16h3v3h-3zM8 6.5h8M7 8l4 8M17 8l-4 8"), group: "Research" },
  { path: "evaluation", label: "Evaluation", icon: I("M4 20V10M10 20V4M16 20v-7M22 20H2"), group: "Research" },
  { path: "memory", label: "Verified memory", icon: I("M12 3c4.4 0 8 1.3 8 3s-3.6 3-8 3-8-1.3-8-3 3.6-3 8-3zM4 6v6c0 1.7 3.6 3 8 3s8-1.3 8-3V6M4 12v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"), group: "Trust" },
  { path: "integrity", label: "Chain integrity", icon: I("M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6zM8.5 12l2.5 2.5 4.5-5"), group: "Trust" },
];

function Logo() {
  return (
    <svg viewBox="0 0 64 64" aria-hidden="true">
      <defs>
        <linearGradient id="lg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#fe4101" />
          <stop offset="1" stopColor="#ff8a5c" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="16" fill="#141414" />
      <circle cx="28" cy="28" r="13" fill="none" stroke="url(#lg)" strokeWidth="5" />
      <path d="M38 38l12 12" stroke="url(#lg)" strokeWidth="6" strokeLinecap="round" />
      <circle cx="28" cy="28" r="4" fill="#fe4101" />
    </svg>
  );
}

function Page({ route }: { route: string[] }) {
  const [p, a, b, c] = route;
  switch (p ?? "") {
    case "":
      return <MonitorHome />;
    case "upload":
      return <Upload />;
    case "connect":
      return <Connect />;
    case "entry":
      return <DataEntry />;
    case "streams":
      if (!a) return <MonitorHome />;
      if (b === "alerts") return <Alerts sid={a} />;
      if (b === "cases" && c) return <AlertDetail sid={a} caseId={c} />;
      return <StreamView sid={a} />;
    case "research":
      return <Overview />;
    case "pipeline":
      return <Pipeline />;
    case "candidates":
      return <Candidates />;
    case "cases":
      return a && b ? <CaseDetail setup={a} caseId={b} /> : <Cases initialSetup={a} />;
    case "patterns":
      return <Patterns />;
    case "memory":
      return <Memory />;
    case "integrity":
      return <Integrity />;
    case "evaluation":
      return <Evaluation />;
    default:
      return (
        <div className="empty">
          <p className="empty-title">Page not found</p>
          <a href={href("")}>Back to monitoring</a>
        </div>
      );
  }
}

export default function App() {
  const route = useRoute();
  const health = useApi(() => api.pipeline(), [], 5000);
  const groups = [...new Set(NAV.map((n) => n.group))];
  const online = !health.error && health.data !== undefined;
  return (
    <div className="shell">
      <aside className="sidebar">
        <a className="brand" href={href("")}>
          <Logo />
          <span>
            <b>FraudScope</b>
            <small>transaction fraud monitor</small>
          </span>
        </a>
        <nav aria-label="Main">
          {groups.map((g) => (
            <div key={g} style={{ marginBottom: 12 }}>
              <p className="nav-label">{g}</p>
              <ul className="nav">
                {NAV.filter((n) => n.group === g).map((n) => (
                  <li key={n.path}>
                    <a href={href(n.path)} aria-current={(route[0] ?? "") === n.path || n.also?.includes(route[0] ?? "") ? "page" : undefined}>
                      {n.icon}
                      {n.label}
                    </a>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <p>
            <Dot tone={online ? "teal" : "rose"} pulse={online} label={online ? "API online" : "API offline"} />
            {online ? "API connected" : "API unreachable"}
          </p>
          {health.data?.running && (
            <p>
              <Dot tone="violet" pulse label="Pipeline running" />
              Pipeline running…
            </p>
          )}
        </div>
      </aside>
      <main id="main">
        <Page route={route} />
      </main>
    </div>
  );
}
