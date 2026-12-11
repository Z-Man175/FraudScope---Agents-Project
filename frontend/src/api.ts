// Typed client for the FraudScope API (src/api/app.py).

export type Num = number | null;

export interface StageInfo {
  stage: string;
  owner: string;
  description: string;
  outputs_present: boolean;
  status: "done" | "pending" | "queued" | "running" | "failed" | "skipped";
  started?: string;
  finished?: string;
  seconds?: number;
  error?: string;
}

export interface SetupMetrics {
  setup: string;
  label: string;
  precision: Num;
  recall: Num;
  f1: Num;
  fpr: Num;
  pr_auc: Num;
  alerts_per_confirmed_fraud: Num;
  alerts: Num;
  tp: Num;
}

export interface Overview {
  workspace: string;
  data_source: { csv: string; present: boolean; size_mb: Num; synthetic_scenarios: boolean };
  splits: Record<string, { rows: number; fraud: number; step_min: number; step_max: number }>;
  candidates: { count: number; fraud: number; by_source: Record<string, number> };
  evaluation: { n_eval?: number; n_fraud?: number; n_candidates?: number; llm_modes?: string[]; replay?: Replay | null };
  memory: MemoryRunInfo | null;
  setups: SetupMetrics[];
  stages: StageInfo[];
  team: { name: string; role: string }[];
}

export interface Replay {
  setup: string;
  seed: number;
  cases: number;
  identical_cases: number;
  replay_consistency: number;
}

export interface MemoryRunInfo {
  run: number;
  seed_cases: number;
  seconds: number;
  eligible: number;
  pending_anchor: number;
  superseded: number;
  quarantined: number;
  rejected: number;
  analyst_queue: number;
  alerts: number;
  embedder?: string;
  chain?: string;
  chain_verifier?: string | null;
}

export interface PipelineState {
  stages: StageInfo[];
  run: { started?: string; finished?: string; stages?: string[]; state?: string } | null;
  running: boolean;
  all_stages: string[];
  default_stages: string[];
  owners: Record<string, string>;
}

export interface Candidate {
  rank: number;
  txn_id: string;
  step: number;
  type: string;
  amount: number;
  nameOrig: string;
  nameDest: string;
  source: string;
  ranking_score: number;
  combined_anomaly_score: number;
  setup_a_gb_prob: number;
  pattern_score: number;
  pattern_types: string;
  pattern_reasons: string;
  isFraud: number;
}

export interface CaseRow {
  case_id: string;
  txn_id: string;
  step: number;
  status: string;
  reviewer_verdict: string | null;
  final_label: number | null;
  claim: string;
  confidence: number;
  evidence_rounds_used: number;
  memory_hints: number;
  pattern_types: string;
  amount: Num;
  type: string | null;
  rank: number | null;
}

export interface MemoryHint {
  case_id: string;
  version: number;
  txn_id: string;
  outcome: string;
  final_label: number;
  pattern_types: string[];
  evidence_for: string[];
  evidence_against: string[];
  score: number;
  score_breakdown: Record<string, number>;
  score_reasons: string;
  integrity: { verified: boolean; record_id: string; tx_hash: string | null };
}

export interface ReviewRound {
  round: number;
  verdict: string;
  reason: string;
  evidence_requests?: { request_type?: string; reason?: string }[] | string[];
}

export interface CaseRecord {
  case_id: string;
  setup: string;
  txn_id: string;
  step: number;
  status: string;
  reviewer_verdict: string | null;
  evidence_rounds_used: number;
  review_history: ReviewRound[];
  final_label: number | null;
  label_source: string | null;
  verifier: string | null;
  case: {
    claim: string;
    confidence: number;
    evidence_for: string[];
    evidence_against: string[];
    detector_scores: Record<string, number | string>;
    tool_summaries: Record<string, Record<string, unknown>>;
    memory_hints: MemoryHint[];
    account_ids: { nameOrig: string; nameDest: string };
    model_version: string;
    prompt_version: string;
  };
}

export interface Explanation {
  grounded: number;
  consistent: number;
  memory_ok: number | null;
}

export interface CaseDetail {
  record: CaseRecord;
  candidate: Candidate | null;
  explanation: Explanation;
  across_setups: Record<string, { status: string; confidence: number; reviewer_verdict: string | null }>;
}

export interface PatternEvent {
  event_id: string;
  pattern_type: string;
  primary_account: string;
  involved_accounts: string[];
  involved_steps: number[];
  window_start: number;
  window_end: number;
  txn_ids: string[];
  pattern_score: number;
  reason: string;
  scenario?: { pattern_name: string; fraud: boolean; lookalike: boolean };
}

export interface MemoryItem {
  case_id: string;
  version: number;
  status: string;
  outcome: string;
  pattern_types: string;
  amount: number;
  event_step: number;
  record_id: string;
  commitment: string;
  tx_hash: string | null;
  anchored_at: string | null;
  summary: string;
  importance: number;
  quality: number;
}

export interface MemoryOverview {
  available: boolean;
  counts?: Record<string, number>;
  by_outcome?: Record<string, number>;
  by_pattern?: Record<string, number>;
  verified_against_chain?: boolean;
  chain?: string;
  embedder?: string;
  total?: number;
  items?: MemoryItem[];
  alerts?: { kind: string; case_id: string | null; detail: string; created_at: string | null }[];
}

export interface IntegrityReport {
  chain: string;
  n_cases: number;
  vector_search?: string;
  tamper: { kind: string; tampered: number; detected: number; detection_rate: number; false_alarms: number }[];
  write_checks: { check: string; expected: string; observed: string; passed: boolean }[];
  overhead: Record<string, number>;
}

export interface IntegrityState {
  networks: { network: string; rpc: string; online: boolean; block?: number; chain_id?: number; client?: string }[];
  deployments: Record<string, { address: string; chainId: number; deployedAt: string }>;
  reports: Record<string, IntegrityReport>;
  memory: { verified_against_chain: boolean; chain: string };
}

export interface MetricsState {
  summary: Record<string, number | string>[];
  stats: Record<string, { bootstrap_f1: Record<string, number>; mcnemar: Record<string, number> }>;
  explanation_quality: Record<string, Record<string, { mean: Num; std: Num }>>;
  replay: Replay | null;
  timings: { setup: string; run: number; seconds: number; cases: number }[];
  llm_modes: string[];
  setups: Record<string, string>;
}

export interface InvestigateResult {
  record: CaseRecord;
  seconds: number;
  ground_truth: number | null;
  explanation: Explanation;
  verified_against_chain: boolean;
}

// ---------------------------------------------------------------- monitor

export type Field = "step" | "timestamp" | "type" | "amount" | "nameOrig" | "nameDest" | "isFraud";
export type ColumnMapping = Record<Field, string | null>;

export interface UploadInfo {
  upload_id: string;
  file: string;
  size_mb: number;
  rows: number;
  columns: string[];
  sample: Record<string, unknown>[];
  guess: ColumnMapping;
  paysim: boolean;
  ignored: string[];
}

export type StreamStatus = "preparing" | "ready" | "running" | "paused" | "done" | "stopped" | "failed" | "interrupted";

export interface StreamCounts {
  candidates: number;
  investigated: number;
  alerts: number;
  review: number;
  cleared: number;
  pattern_events: number;
  true_alerts: number;
  labelled_fraud_seen: number;
}

export interface StreamSummary {
  id: string;
  name: string;
  kind: "replay" | "live";
  created_at: string;
  status: StreamStatus;
  phase: string;
  source_file: string | null;
  time_mode: string;
  start_time: string | null;
  has_labels: boolean;
  speed: number;
  max_cases_per_hour: number;
  first_step: number | null;
  last_step: number | null;
  current_step: number | null;
  rows_total: number;
  rows_seen: number;
  dropped: Record<string, number>;
  counts: StreamCounts;
  error: string | null;
  finished_at: string | null;
  decided: number;
  progress: number;
  loaded: boolean;
}

export interface HourPoint {
  step: number;
  time: string | null;
  txns: number;
  candidates: number;
  alerts: number;
  review: number;
}

export type Verdict = "alert" | "review" | "cleared";

export interface AlertRow {
  case_id: string;
  txn_id: string;
  external_id: string | null;
  verdict: Verdict;
  flagged_step: number;
  flagged_at: string | null;
  txn_step: number;
  txn_time: string | null;
  nameOrig: string;
  nameDest: string;
  amount: number;
  type: string;
  confidence: number | null;
  claim: string | null;
  pattern_types: string;
  source: string;
  ranking_score: number;
  memory_hints: number;
  truth: number | null;
  reviewer_verdict: string | null;
  reason: string | null;
  decision: number | null;
}

export interface AnalystDecision {
  label: number;
  note: string;
  decided_at: string;
  memory: string;
  version: number | null;
  reasons: string[];
  memory_status: string;
}

export interface MonitorMemory {
  state: "not_started" | "loading" | "seeding" | "ready" | "unavailable";
  detail: string;
  chain: string;
  counts: Record<string, number>;
}

export interface MonitorStatus {
  models_ready: boolean;
  models_message: string;
  scoring: { top_k: number; alpha: number; blend_w: number; gb_threshold: number } | null;
  memory: MonitorMemory;
  paysim: { present: boolean; path: string; size_mb: number | null };
  streams: StreamSummary[];
}

export interface AlertCase {
  entry: AlertRow & { evidence_for: string[]; evidence_against: string[]; reviewer_reason: string | null; anomaly_score: number; pattern_score: number; record: CaseRecord };
  decision: AnalystDecision | null;
  explanation: Explanation;
  stream: { id: string; name: string; has_labels: boolean };
}

export interface EntryInput {
  amount: number;
  nameOrig: string;
  nameDest: string;
  type?: string | null;
  step?: number | null;
  timestamp?: string | null;
  stream_id?: string | null;
  exclude_txn_id?: string | null;
}

export interface EntryResult {
  verdict: Verdict;
  transaction: { txn_id: string; step: number; type: string; amount: number; nameOrig: string; nameDest: string };
  time: string | null;
  context: { stream: string | null; sender_history: number; receiver_history: number };
  scores: { gb_probability: number; setup_a_flag: number; gb_threshold: number; combined_anomaly_score: number; pattern_score: number; ranking_score: number; alpha: number; blend_w: number; validation_rows: number };
  patterns: { type: string; score: number; reason: string; transactions: number }[];
  features: Record<string, number | null>;
  record: CaseRecord;
  explanation: Explanation;
  seconds: number;
}

export interface EntryExample {
  step: number;
  type: string;
  amount: number;
  nameOrig: string;
  nameDest: string;
  txn_id: string;
  timestamp: string | null;
  label?: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep status text */
    }
    throw new ApiError(res.status, msg);
  }
  return res.json() as Promise<T>;
}

const qs = (params: Record<string, string | number | undefined>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  overview: () => request<Overview>("/api/overview"),
  pipeline: () => request<PipelineState>("/api/pipeline"),
  pipelineLog: (offset: number) => request<{ text: string; offset: number; size: number }>(`/api/pipeline/log${qs({ offset })}`),
  runPipeline: (body: { stages?: string[]; from_stage?: string; n_runs?: number; chain?: string; embedder?: string; split?: string }) =>
    request<{ started: boolean; pid: number; command: string }>("/api/pipeline/run", { method: "POST", body: JSON.stringify(body) }),
  metrics: () => request<MetricsState>("/api/metrics"),
  candidates: (p: { split?: string; q?: string; source?: string; limit?: number; offset?: number }) =>
    request<{ total: number; rows: Candidate[] }>(`/api/candidates${qs(p)}`),
  patterns: (split = "test") => request<{ split: string; events: PatternEvent[]; counts: Record<string, number> }>(`/api/patterns${qs({ split })}`),
  cases: (p: { setup: string; status?: string; q?: string; limit?: number; offset?: number }) =>
    request<{ setup: string; total: number; status_counts: Record<string, number>; rows: CaseRow[] }>(`/api/cases${qs(p)}`),
  caseDetail: (setup: string, id: string) => request<CaseDetail>(`/api/cases/${encodeURIComponent(setup)}/${encodeURIComponent(id)}`),
  memory: (p: { limit?: number; outcome?: string; q?: string }) => request<MemoryOverview>(`/api/memory${qs(p)}`),
  memoryCase: (id: string) =>
    request<{ case_id: string; versions: { version: number; status: string; outcome: string; record_id: string; commitment: string; tx_hash: string | null; correction_reason: string | null; chain_check: boolean | null; payload: Record<string, unknown> }[]; verified_against_chain: boolean }>(
      `/api/memory/case/${encodeURIComponent(id)}`,
    ),
  memorySearch: (body: Record<string, string | number | undefined>) =>
    request<{ query: Record<string, unknown>; hits: MemoryHint[]; ms: number; verified_against_chain: boolean }>("/api/memory/search", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  integrity: () => request<IntegrityState>("/api/integrity"),
  integrityCheck: () =>
    request<{ ok: boolean; checked: number; tampered: unknown[]; missing_on_chain: unknown[]; deleted_from_storage: unknown[]; ms: number }>("/api/integrity/check", { method: "POST" }),
  investigate: (txn_id: string, setup = "D") =>
    request<InvestigateResult>("/api/investigate", { method: "POST", body: JSON.stringify({ txn_id, setup }) }),
  monitor: {
    entry: (body: EntryInput) => request<EntryResult>("/api/monitor/entry", { method: "POST", body: JSON.stringify(body) }),
    entryExample: (stream_id: string, kind: "fraud" | "normal") => request<EntryExample>(`/api/monitor/entry/example${qs({ stream_id, kind })}`),
    status: () => request<MonitorStatus>("/api/monitor/status"),
    upload: async (file: File): Promise<UploadInfo> => {
      const body = new FormData();
      body.append("file", file);
      const res = await fetch("/api/monitor/uploads", { method: "POST", body });
      if (!res.ok) {
        const d = await res.json().catch(() => ({ detail: res.statusText }));
        throw new ApiError(res.status, typeof d.detail === "string" ? d.detail : res.statusText);
      }
      return res.json();
    },
    usePaysim: () => request<UploadInfo>("/api/monitor/uploads/paysim", { method: "POST" }),
    createStream: (body: { upload_id: string; mapping: ColumnMapping; name?: string; start_time?: string | null; speed: number; max_cases_per_hour: number }) =>
      request<StreamSummary>("/api/monitor/streams", { method: "POST", body: JSON.stringify(body) }),
    createLive: (body: { name: string; start_time?: string | null; max_cases_per_hour: number }) =>
      request<StreamSummary>("/api/monitor/live", { method: "POST", body: JSON.stringify(body) }),
    stream: (sid: string, feed = 25) => request<{ stream: StreamSummary; series: HourPoint[]; feed: AlertRow[] }>(`/api/monitor/streams/${encodeURIComponent(sid)}${qs({ feed })}`),
    control: (sid: string, action: "pause" | "resume" | "stop") =>
      request<StreamSummary>(`/api/monitor/streams/${encodeURIComponent(sid)}/control`, { method: "POST", body: JSON.stringify({ action }) }),
    alerts: (sid: string, p: { verdict?: string; q?: string; decided?: string; sort?: string; limit?: number; offset?: number }) =>
      request<{ total: number; counts: Record<Verdict, number>; rows: AlertRow[]; has_labels: boolean }>(`/api/monitor/streams/${encodeURIComponent(sid)}/alerts${qs(p)}`),
    csvUrl: (sid: string, verdict = "flagged") => `/api/monitor/streams/${encodeURIComponent(sid)}/alerts.csv${qs({ verdict })}`,
    case: (sid: string, cid: string) => request<AlertCase>(`/api/monitor/streams/${encodeURIComponent(sid)}/cases/${encodeURIComponent(cid)}`),
    decide: (sid: string, cid: string, label: 0 | 1, note: string) =>
      request<AnalystDecision>(`/api/monitor/streams/${encodeURIComponent(sid)}/cases/${encodeURIComponent(cid)}/decision`, {
        method: "POST",
        body: JSON.stringify({ label, note }),
      }),
  },
};
