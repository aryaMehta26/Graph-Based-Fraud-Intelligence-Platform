import { Panel } from './PageShell';

// Two-card row on the LLM page (layout from the aish/gemma-rag branch).
// Left: the investigator verdict with cited supporting and contradicting claims (report v3).
// Right: why M4 flagged the alert, from code-computed SHAP contributions (never written by the LLM).

type Claim = { claim: string; evidence_ids: string[] };
type Contribution = { feature: string; value: unknown; shap: number; plain: string };

const VERDICT_STYLE: Record<string, string> = {
  SUPPORTED: 'bg-[#fff0f2] text-[#d92d4b]',
  NOT_SUPPORTED: 'bg-[#e9fbf4] text-[#059669]',
  INSUFFICIENT_EVIDENCE: 'bg-[#fff7e3] text-[#b45309]',
};
const VERDICT_TEXT: Record<string, string> = {
  SUPPORTED: 'The evidence supports the alert',
  NOT_SUPPORTED: 'The evidence does not support the alert',
  INSUFFICIENT_EVIDENCE: 'Not enough evidence to decide',
};

function asClaims(value: unknown): Claim[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object')
    .map((item) => ({ claim: String(item.claim ?? ''), evidence_ids: Array.isArray(item.evidence_ids) ? item.evidence_ids.map(String) : [] }))
    .filter((item) => item.claim);
}

export function asContributions(value: unknown): Contribution[] {
  if (!Array.isArray(value)) return [];
  return value
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === 'object')
    .map((item) => ({ feature: String(item.feature ?? ''), value: item.value, shap: Number(item.shap ?? 0), plain: String(item.plain ?? '') }))
    .filter((item) => item.plain && Number.isFinite(item.shap));
}

function ClaimList({ title, claims, empty }: { title: string; claims: Claim[]; empty: string }) {
  return <>
    <p className="mt-4 font-bold text-[#10284b]">{title}</p>
    <ul className="mt-2 space-y-2 text-sm leading-6 text-[#48658a]">
      {claims.length ? claims.map((item, index) => <li key={`${title}-${index}`} className="rounded-xl border border-[#dce7f2] p-3">
        {item.claim}
        <span className="mt-1 flex flex-wrap gap-1">{item.evidence_ids.map((id) => <span key={id} className="rounded-full bg-[#eaf3ff] px-2 py-0.5 font-mono text-[11px] font-bold text-[#0877ff]">{id}</span>)}</span>
      </li>) : <li className="list-disc pl-1 ml-5">{empty}</li>}
    </ul>
  </>;
}

export default function VerificationPanels({ report, whyFlagged }: { report: Record<string, unknown> | null; whyFlagged: unknown }) {
  const assessment = (report?.assessment ?? null) as Record<string, unknown> | null;
  const verification = (report?.verification ?? null) as Record<string, unknown> | null;
  const isV3 = Boolean(assessment && typeof assessment.verdict === 'string');
  const verdict = isV3 ? String(verification?.final_verdict ?? assessment?.verdict) : '';
  const supporting = isV3 ? asClaims(report?.supporting) : [];
  const contradicting = isV3 ? asClaims(report?.contradicting) : [];
  const reasons = asContributions(whyFlagged);
  const maxShap = Math.max(...reasons.map((item) => Math.abs(item.shap)), 1e-9);

  return <div className="mt-4 grid gap-4 lg:grid-cols-2">
    <Panel title="Alert verification">
      {isV3 ? <div className={`rounded-xl p-4 ${VERDICT_STYLE[verdict] ?? 'bg-[#eef3f9] text-[#607590]'}`}>
        <p className="text-xs font-bold uppercase tracking-wide opacity-80">Verified investigator verdict</p>
        <p className="mt-1 text-xl font-bold">{verdict.replace(/_/g, ' ')}</p>
        <p className="mt-1 text-sm">{VERDICT_TEXT[verdict] ?? ''}{assessment?.pattern && assessment.pattern !== 'NONE' ? ` · pattern ${String(assessment.pattern)}` : ''}</p>
      </div> : <div className="rounded-xl bg-[#eef3f9] p-4 text-[#607590]">
        <p className="text-xs font-bold uppercase tracking-wide">Verified investigator verdict</p>
        <p className="mt-1 text-xl font-bold">NOT VERIFIED YET</p>
        <p className="mt-1 text-sm">{report ? 'This report has no cited claims to check, so no verdict is shown. The detector score alone is not a verdict.' : 'Run the investigator to get a verdict backed by cited evidence.'}</p>
      </div>}
      <ClaimList title="Supporting evidence" claims={supporting} empty={isV3 ? 'No supporting claims.' : 'Shown when the investigator returns cited claims.'} />
      <ClaimList title="Contradicting evidence" claims={contradicting} empty={isV3 ? 'No contradicting claims.' : 'Shown when the investigator returns cited claims.'} />
    </Panel>
    <Panel title="Why M4 flagged it">
      {reasons.length ? <>
        <ol className="space-y-3">{reasons.map((item, index) => <li key={`${item.feature}-${index}`} className="rounded-xl border border-[#dce7f2] p-3 text-sm text-[#48658a]">
          <div className="flex items-baseline justify-between gap-3"><span><span className="mr-2 font-bold text-[#0877ff]">{index + 1}.</span>{item.plain}</span><span className="shrink-0 font-mono text-xs font-bold text-[#d92d4b]">{item.shap >= 0 ? '+' : ''}{item.shap.toFixed(2)}</span></div>
          <div className="mt-2 h-1.5 rounded-full bg-[#eef3f9]"><div className="h-1.5 rounded-full bg-[#f0445e]" style={{ width: `${Math.max(4, (Math.abs(item.shap) / maxShap) * 100)}%` }} /></div>
          <span className="mt-1 block font-mono text-[11px] text-[#8aa0b8]">{item.feature} = {String(item.value ?? '—')}</span>
        </li>)}</ol>
        <p className="mt-4 text-xs text-[#607590]">Exact SHAP contributions (XGBoost pred_contribs) to the M4 score, computed by code. The LLM never writes this list.</p>
      </> : <p className="text-sm text-[#48658a]">No detector explanation for this transaction. It is computed for alerts at or above the review threshold.</p>}
    </Panel>
  </div>;
}
