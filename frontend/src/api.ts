export interface ProcessContext {
  material: "PLA" | "PETG" | "ABS" | "ASA";
  layer_height_mm: number;
  brim_enabled: boolean;
  brim_width_mm: number;
  supports_enabled: boolean;
}

export interface Hotspot {
  id: string;
  kind: "peel" | "cantilever" | "overhang";
  anomaly_class: string;
  center_mm: [number, number, number];
  bbox_mm: [number, number, number, number, number, number];
  layer_start: number;
  layer_end: number;
  peak_index: number;
  prior_strength: number;
  n_voxels: number;
  level: "hotspot" | "watch";
}

export interface PrintRiskProfile {
  id: string;
  model_name: string;
  model_hash: string;
  process_context: ProcessContext;
  rotation_deg: number;
  escalated: boolean;
  escalation_reasons: string[];
  hotspots: Hotspot[];
  rois: Record<string, [number, number, number, number] | null>;
  occluded: Record<string, boolean>;
  recommended_rotation_deg: number | null;
  total_layers: number;
  calibrated: boolean;
  synthetic: boolean;
}

export interface VoxelPayload {
  count: number;
  total_solid: number;
  model_voxels: number;
  pitch_mm: number;
  height_mm: number;
  centers: number[];
  peel: number[];
  cant: number[];
  overhang: number[];
  brim: number[];
  support: number[];
  layer: number[];
}

export interface ConformalDecision {
  point_peel: number;
  point_cant: number;
  upper_peel: number;
  upper_cant: number;
  width_peel: number;
  width_cant: number;
  escalate: boolean;
  reasons: string[];
  verdict: string;
  uncalibrated_verdict: string;
}

export interface AnalyzeBundle {
  profile: PrintRiskProfile;
  voxels: VoxelPayload;
  source: "gnn" | "fea";
  surrogate_loaded: boolean;
  checkpoint: string | null;
  decision: ConformalDecision | null;
  peaks: { peel: number; cant: number };
  timings: { gnn_ms: number | null; fea_ms: number | null };
  visible_fraction: Record<string, number>;
  rotation_scores: Record<string, number>;
  camera: {
    position_mm: [number, number, number];
    target_mm: [number, number, number];
    hfov_deg: number;
    calibration: CalibrationData;
  };
}

export interface PresetItem {
  id: string;
  label: string;
  family: string;
  params: Record<string, number>;
  context: Partial<ProcessContext>;
}

export interface CalibrationData {
  image_size: [number, number];
  bed_size_mm: [number, number];
  hfov_deg: number;
  corners_px: [number, number][];
  synthetic: boolean;
}

export interface SessionSummary {
  id: string;
  outcome: string | null;
  duration_s: number;
  n_frames: number;
  synthetic: boolean;
  filament?: string;
  printer_model?: string;
  source?: string;
  has_profile?: boolean;
  scenario?: string;
  preset_id?: string;
}

export interface Labels {
  outcome: string | null;
  onset_ts: number | null;
  unrecoverable_ts: number | null;
  notes: string;
  boxes?: unknown[];
}

export interface AlertEv {
  id: string;
  ts: number;
  cls: string;
  category: string;
  level: string;
  risk: number;
  kind: string;
}

export interface Diagnosis {
  anomaly_class: string;
  visual_evidence: string;
  physics_evidence?: string;
  hotspot_ids?: string[];
  telemetry_evidence: { field: string; value: unknown }[];
  confidence: string;
  abstain: boolean;
  abstain_reason: string | null;
  checks: string[];
}

export interface EvidenceInfo {
  alert: AlertEv;
  frames: { offset_s: number; ts: number; file: string }[];
  diagnosis?: Diagnosis | null;
}

export interface TimelinePoint {
  ts: number;
  risk: number;
  level: string;
  per_class: Record<string, number>;
  prior?: Record<string, number>;
}

export interface Timeline {
  points: TimelinePoint[];
  alerts: AlertEv[];
  duration_s: number;
  labels: Labels;
  risk_profile?: PrintRiskProfile | null;
}

export interface Aggregate {
  sessions: number;
  hours: number;
  faph: number;
  false_alarms: number;
  failure_sessions: number;
  failure_recall: number | null;
  median_lead_time_s: number | null;
  median_detection_latency_s: number | null;
}

export interface EvalReport {
  name?: string;
  split: string;
  session_ids: string[];
  synthetic: boolean;
  created: string;
  configs: Record<string, { aggregate: Aggregate; by_scenario?: Record<string, Aggregate> }>;
  gate: Record<string, { faph: number; max_faph: number; pass: boolean; reason?: string }>;
}

export interface PreprintBenchmark {
  synthetic: boolean;
  note: string;
  data_dir: string;
  risk_threshold: number;
  alpha: number;
  id_test?: {
    n: number;
    n_unsafe: number;
    escalation_rate: number;
    uncalibrated_unsafe_false_negatives: number;
    morphcheck_unsafe_false_negatives: number;
    peel_mae: number;
    peel_r2: number;
    cant_mae: number;
    cant_r2: number;
  };
  ood?: {
    n: number;
    n_unsafe: number;
    escalation_rate: number;
    uncalibrated_unsafe_false_negatives: number;
    morphcheck_unsafe_false_negatives: number;
    peel_mae: number;
    peel_r2: number;
    cant_mae: number;
    cant_r2: number;
  };
  latency?: { gnn_ms: number; fea_ms: number; speedup: number; device: string };
}

export interface Settings {
  intervention_level: string;
  vlm_provider: string;
  vlm_openai_model: string;
  vlm_qwen_model: string;
  printer_host: string;
  printer_serial: string;
  printer_access_code_set: boolean;
  camera_index: number;
}

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {};
  if (!(init?.body instanceof FormData)) {
    headers["Content-Type"] = "application/json";
  }
  const r = await fetch(url, { headers, ...init });
  if (!r.ok) {
    let msg = r.statusText;
    try {
      msg = (await r.json()).detail ?? msg;
    } catch {
      /* ignore */
    }
    throw new Error(`${r.status}: ${msg}`);
  }
  return r.json() as Promise<T>;
}

export const api = {
  presets: () =>
    req<{
      presets: PresetItem[];
      surrogate: { loaded: boolean; checkpoint: string | null; device: string };
      bed_size_mm: [number, number];
    }>("/api/preprint/presets"),
  analyzeJson: (body: Record<string, unknown>) =>
    req<AnalyzeBundle>("/api/preprint/analyze", { method: "POST", body: JSON.stringify(body) }),
  analyzeUpload: (file: File, payload: Record<string, unknown>) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("payload", JSON.stringify(payload));
    return req<AnalyzeBundle>("/api/preprint/analyze", { method: "POST", body: fd });
  },
  saveProfile: (id: string) =>
    req<{ saved: boolean; id: string; profile: PrintRiskProfile }>(`/api/preprint/profiles/${id}/save`, {
      method: "POST",
    }),
  profiles: () => req<PrintRiskProfile[]>("/api/preprint/profiles"),
  profileBundle: (id: string) => req<AnalyzeBundle>(`/api/preprint/profiles/${id}`),
  preprintBenchmark: () => req<PreprintBenchmark | null>("/api/preprint/benchmark"),
  getCalibration: () => req<{ mode: string; calibration: CalibrationData }>("/api/calibration"),
  saveCalibration: (corners_px: number[][], image_size: [number, number]) =>
    req<{ mode: string; calibration: CalibrationData }>("/api/calibration", {
      method: "POST",
      body: JSON.stringify({ corners_px, image_size }),
    }),
  resetCalibration: () => req<{ mode: string; calibration: CalibrationData }>("/api/calibration", { method: "DELETE" }),
  sessions: () => req<SessionSummary[]>("/api/sessions"),
  session: (id: string) =>
    req<SessionSummary & { labels: Labels; events: Record<string, unknown>[]; alerts: EvidenceInfo[]; risk_profile?: PrintRiskProfile | null }>(
      `/api/sessions/${id}`
    ),
  sessionProfile: (id: string) =>
    req<{ profile: PrintRiskProfile | null; voxels: VoxelPayload | null }>(`/api/sessions/${id}/risk_profile`),
  frames: (id: string) => req<{ name: string; ts: number }[]>(`/api/sessions/${id}/frames`),
  frameUrl: (id: string, name: string) => `/api/sessions/${id}/frames/${name}`,
  alertFileUrl: (sid: string, aid: string, file: string) => `/api/sessions/${sid}/alerts/${aid}/${file}`,
  timeline: (id: string, ablation = "full") => req<Timeline>(`/api/sessions/${id}/timeline?ablation=${ablation}`),
  saveLabels: (id: string, l: Labels) =>
    req<Labels>(`/api/sessions/${id}/labels`, { method: "PUT", body: JSON.stringify(l) }),
  startMonitor: (body: Record<string, unknown>) =>
    req<{ session_id: string; level: string; ablation: string; risk_profile_id: string | null; recording_only?: boolean }>(
      "/api/monitor/start",
      { method: "POST", body: JSON.stringify(body) }
    ),
  stopMonitor: () => req<unknown>("/api/monitor/stop", { method: "POST" }),
  monitorStatus: () =>
    req<{
      running: boolean;
      session_id: string | null;
      ablation: string | null;
      risk_profile: PrintRiskProfile | null;
      events: Record<string, unknown>[];
      pending: Record<string, unknown>[];
    }>("/api/monitor/status"),
  intervene: (id: string, action: "confirm" | "dismiss") =>
    req<Record<string, unknown>>(`/api/interventions/${id}/${action}`, { method: "POST" }),
  evalRun: () => req<EvalReport>("/api/eval/run", { method: "POST" }),
  evalReports: () => req<EvalReport[]>("/api/eval/reports"),
  settings: () => req<Settings>("/api/settings"),
  saveSettings: (s: Record<string, unknown>) =>
    req<Settings>("/api/settings", { method: "PUT", body: JSON.stringify(s) }),
};

export function wsUrl(): string {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}/ws/live`;
}

export const fmt = (v: number | null | undefined, nd = 2) =>
  v === null || v === undefined || Number.isNaN(v) ? "-" : v.toFixed(nd);
