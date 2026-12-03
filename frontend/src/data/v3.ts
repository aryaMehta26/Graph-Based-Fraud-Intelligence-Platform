// Client for the v3 investigator endpoints of scripts/live_dashboard_api.py.
const api = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '';

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${api}${path}`, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error((body as { error?: string }).error || `API returned ${response.status}`);
  return body as T;
}

export type V3Source = 'dev' | 'replay' | 'live';
export type V3Verdict = 'SUPPORTED' | 'NOT_SUPPORTED' | 'INSUFFICIENT_EVIDENCE';

export type V3CaseRow = {
  case_id: string; as_of: string; from: string; to: string; amount: number; currency: string; format: string;
  score: number; rules: V3Verdict; is_laundering?: boolean; pattern?: string | null; target_verdict?: V3Verdict;
  'llama-dropout'?: V3Verdict; 'llama-v3'?: V3Verdict;
};

export type V3Claim = { claim: string; evidence_ids: string[] };
export type V3Report = {
  case_id: string;
  detector: { model: string; score: number; threshold: number; calibrated_probability?: number | null };
  why_flagged: { detector_explanation: { feature: string; value: unknown; shap: number; plain: string }[]; behavioral_explanation: V3Claim[] };
  assessment: { verdict: V3Verdict; pattern: string; risk_level: string };
  supporting: V3Claim[]; contradicting: V3Claim[]; missing: string[]; recommended_actions: string[];
  verification?: { final_verdict: V3Verdict; flags: string[]; citations_valid: number; citations_invalid: number; structural_check?: string };
  provenance?: Record<string, unknown>;
};
export type V3StandsOut = { error?: string; points?: V3Check[]; problems?: string[]; checks_read?: number; latency_s?: number };
export type V3ReportEntry = { label: string; report: V3Report; attempts: Record<string, unknown>[] | null; latency_s: number | null; stands_out?: V3StandsOut | null };
export type V3Evidence = { id: string; kind: string; as_of: string; data: Record<string, unknown> };
export type V3CaseDetail = {
  case_id: string; source: V3Source;
  case: { alert: Record<string, unknown>; detector: Record<string, unknown>; evidence: V3Evidence[] };
  reports: Record<string, V3ReportEntry>;
  label?: { is_laundering: boolean; pattern: string | null; target_verdict: V3Verdict; target_pattern: string; rubric_reason: string };
};

export const getV3Status = () => request<{ llm_enabled: boolean; saved_runs: Record<string, string>; replay_cases: number }>('/api/v3/status');
export const getV3Cases = (source: V3Source) => request<{ items: V3CaseRow[] }>(`/api/v3/cases?source=${source}`);
export const getV3Case = (id: string) => request<V3CaseDetail>(`/api/v3/case?id=${encodeURIComponent(id)}`);
export const lookupV3ReplayCase = (alert: { Timestamp: string; src_acct: string; dst_acct: string; amount: number }) => {
  const params = new URLSearchParams({ Timestamp: alert.Timestamp, src_acct: alert.src_acct, dst_acct: alert.dst_acct, amount: String(alert.amount) });
  return request<{ case_id: string | null }>(`/api/v3/lookup?${params.toString()}`);
};
export const runV3 = (caseId: string, investigator: 'rules' | 'llm') => request<{ report: V3Report; attempts: Record<string, unknown>[]; latency_s: number }>(
  '/api/v3/investigate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ case_id: caseId, investigator }) });

// ---- case workflow (queue -> workspace -> decision -> outcomes)
export type V3QueueRow = V3CaseRow & { verdict: V3Verdict; risk: string; pattern: string | null; verdict_by: string; decision: string | null; unusual?: number };
export type V3Check = { check: string; now: string; usual: string; status: 'unusual' | 'normal' | 'info'; evidence_id: string; severity: number };
export type V3Net = { nodes: { id: string; role: string }[]; edges: { from: string; to: string; amount: number; currency: string; time: string; evidence_id: string }[] };
export type V3View = {
  normal_vs_now: V3Check[]; next_steps: { step: string; evidence_id: string }[]; network: V3Net;
  accounts: { account: string; role: string; role_text: string }[];
  summary: { story: string; what_happened: string; why_flagged: string; unusual: V3Check[]; normal: V3Check[]; investigator: string; unusual_count: number; checks: number };
};
export type V3Decision = { action: 'escalate' | 'request_kyc' | 'monitor' | 'close'; note: string; at: string };
export type V3WorkCase = V3CaseDetail & { primary: string; view: V3View; decision: V3Decision | null; chat: V3Turn[] };
export type V3Answer = { answer: string; checks: { cited: string[]; invalid_citations: string[]; uncited: boolean; unknown_accounts: string[]; ungrounded_numbers: string[] }; latency_s: number; mode?: 'modal' | 'local' | 'local-fallback'; fallback_reason?: string; by_code?: boolean; replaced?: number; free_question?: boolean; calls?: { id: string; model: string; at: string; seconds: number; prompt_tokens: number; output_tokens: number }[] };
export type V3Turn = { role: 'user' | 'assistant'; content: string; at?: string; meta?: V3Answer };

const post = <T,>(path: string, body: unknown) => request<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const getV3Queue = (source: V3Source) => request<{ items: V3QueueRow[] }>(`/api/v3/queue?source=${source}`);
export const getV3WorkCase = (id: string) => request<V3WorkCase>(`/api/v3/case?id=${encodeURIComponent(id)}`).then((body) => {
  // The case workflow needs the enriched view, not the older case-detail
  // response. Fail visibly if a stale API is accidentally left on the proxy.
  if (!body || !body.view || !body.primary || !body.reports) {
    throw new Error('The case API is not serving the case-workflow response. Restart the matching API from v3-modal-work on port 8765.');
  }
  return body;
});
export const askV3 = (caseId: string, question: string) => post<V3Answer>('/api/v3/ask', { case_id: caseId, question });
export const clearChatV3 = (caseId: string) => post<{ chat: V3Turn[] }>('/api/v3/chat/clear', { case_id: caseId });
type Side = { total: number; last_7d?: number; last_24h?: number; counterparties?: number; counterparties_7d?: number; main_currency?: string; median_amount?: number; largest_amount?: number; formats?: Record<string, number>; last_time?: string };
export type V3Account = { account: string; found: boolean; as_of?: string; first_seen?: string | null; transactions_before_alert?: number; sent?: Side; received?: Side; role_in_case?: string; history_source?: string; linked_case_accounts?: string[]; note?: string;
  recent?: { time: string; direction: 'sent' | 'received'; counterparty: string; amount: number; currency: string; format: string; in_case: string | null }[] };
export const getV3Account = (caseId: string, id: string) => request<V3Account>(`/api/v3/account?case=${encodeURIComponent(caseId)}&id=${encodeURIComponent(id)}`);
export const decideV3 = (caseId: string, action: V3Decision['action'], note: string) => post<V3Decision>('/api/v3/decision', { case_id: caseId, action, note });
export const getV3StatusFull = () => request<{ llm_enabled: boolean; chat_enabled: boolean; chat_mode?: 'modal' | 'local'; account_history?: string; saved_runs: Record<string, string>; replay_cases: number }>('/api/v3/status');
