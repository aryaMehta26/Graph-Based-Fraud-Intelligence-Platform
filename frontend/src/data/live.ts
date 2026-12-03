export type LivePrediction = {
  case_id: string;
  Timestamp: string;
  src_acct: string;
  dst_acct: string;
  'Amount Paid': number;
  'Payment Format': string;
  xgboost_score: number;
  fraud_probability: number;
  risk_level: string;
  prediction: string;
  source: string;
  investigatable?: boolean;
  review_threshold?: number;
  'Is Laundering'?: number;
  'Payment Currency'?: string;
  red_checks?: number | null;
};

export type LiveReportRow = {
  reportId: string;
  case: string;
  account: string;
  decision: string;
  pattern: string;
  riskLevel: string;
  model: string;
  status: string;
  summary: string;
  evidence: string[];
  actions: string[];
  confidence?: number;
};

const LIVE_REPORTS_KEY = 'data298b-live-reports';

export function loadLiveReports(): LiveReportRow[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(LIVE_REPORTS_KEY) || '[]');
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveLiveReport(report: LiveReportRow) {
  const existing = loadLiveReports().filter((item) => item.reportId !== report.reportId);
  localStorage.setItem(LIVE_REPORTS_KEY, JSON.stringify([report, ...existing].slice(0, 25)));
}

const api = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${api}${path}`, options);
  if (!response.ok) throw new Error((await response.text()) || `Live API returned ${response.status}`);
  return response.json() as Promise<T>;
}

export function getLiveStatus() {
  return request<{ status: string; data_available: boolean; model_available: boolean; gemma_enabled: boolean; gemma_loaded: boolean; model?: string; review_threshold?: number; high_threshold?: number }>('/api/live/status');
}

export function getLivePredictions(limit = 8) {
  return request<{ items: LivePrediction[] }>(`/api/live/predictions?limit=${limit}`);
}

export function getLiveAlerts(limit = 100, stream = false) {
  return request<{ items: LivePrediction[]; review_threshold: number; stream?: boolean }>(`/api/live/alerts?limit=${limit}${stream ? '&stream=1' : ''}`);
}

export const getOtherTypes = () => request<{ items: LivePrediction[] }>('/api/live/other-types');

export function getStream(pos: number, limit = 4) {
  return request<{ items: LivePrediction[]; next: number; length: number; alerts_total: number; payments_total: number }>(`/api/live/stream?pos=${pos}&limit=${limit}`);
}

// asOf limits the neighborhood to transactions at or before the alert, so nothing later is shown.
export function getLiveGraph(accountId: string, asOf?: string) {
  const at = asOf ? `&as_of=${encodeURIComponent(asOf)}` : '';
  return request<{ account: Record<string, unknown>; edges: Record<string, unknown>[]; source: string; as_of?: string | null }>(`/api/graph/${encodeURIComponent(accountId)}?limit=100${at}`);
}

export function runLiveInvestigation(payload: { case_id: string; context: Record<string, unknown> }) {
  return request<{ report: Record<string, unknown>; latency_seconds: number; case_id: string; report_source?: string }>('/api/live/investigate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}
