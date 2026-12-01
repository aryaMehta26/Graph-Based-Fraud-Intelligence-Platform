import { useEffect, useMemo, useState } from 'react';
import PageShell, { Panel, Stat } from '../components/PageShell';
import { getV3Case, getV3Cases, getV3Status, runV3, type V3CaseDetail, type V3CaseRow, type V3Claim, type V3Report, type V3Source, type V3Verdict } from '../data/v3';

// v3 investigator: point-in-time cases, cited reports and verifier results.
// Dev cases show every evaluated investigator side by side with the label; replay alerts (test period) stay blind.

const VERDICT: Record<string, { text: string; style: string }> = {
  SUPPORTED: { text: 'Supported', style: 'bg-[#fff0f2] text-[#d92d4b] border-[#f7b7c2]' },
  NOT_SUPPORTED: { text: 'Not supported', style: 'bg-[#e9fbf4] text-[#059669] border-[#a7e6cf]' },
  INSUFFICIENT_EVIDENCE: { text: 'Insufficient', style: 'bg-[#fff7e3] text-[#b45309] border-[#f4d39a]' },
};
const SHORT: Record<string, string> = { SUPPORTED: 'Supported', NOT_SUPPORTED: 'Not supp.', INSUFFICIENT_EVIDENCE: 'Insuff.' };
const RUN_ORDER = ['rules', 'llama-dropout', 'llama-v3', 'live-rules', 'live-llm'];

function Verdict({ value, small = false }: { value?: string; small?: boolean }) {
  if (!value) return <span className="text-xs text-[#9eb2c9]">—</span>;
  const v = VERDICT[value] ?? { text: value, style: 'bg-[#eef3f9] text-[#607590] border-[#dce7f2]' };
  return <span className={`inline-flex whitespace-nowrap rounded-full border font-bold ${small ? 'px-2 py-0.5 text-[10px]' : 'px-3 py-1 text-xs'} ${v.style}`}>{small ? (SHORT[value] ?? v.text) : v.text}</span>;
}

function EvidenceChip({ id, active, onClick }: { id: string; active: boolean; onClick: () => void }) {
  return <button onClick={onClick} className={`mr-1 mt-1 rounded-md px-1.5 py-0.5 font-mono text-[10px] ${active ? 'bg-[#0877ff] text-white' : 'bg-[#eaf3ff] text-[#0877ff] hover:bg-[#d6e8ff]'}`}>{id}</button>;
}

function Claims({ title, claims, focus, onFocus }: { title: string; claims: V3Claim[]; focus: string; onFocus: (id: string) => void }) {
  return <div className="mt-3"><p className="text-xs font-bold uppercase tracking-wide text-[#607590]">{title}</p>
    {claims.length ? <ul className="mt-1 space-y-2">{claims.map((c, i) => <li key={i} className="text-sm leading-5 text-[#304a6b]">{c.claim}<div>{c.evidence_ids.map((id) => <EvidenceChip key={id} id={id} active={focus === id} onClick={() => onFocus(id)} />)}</div></li>)}</ul>
      : <p className="mt-1 text-sm text-[#9eb2c9]">None</p>}</div>;
}

function ReportCard({ label, report, latency, focus, onFocus }: { label: string; report: V3Report; latency: number | null; focus: string; onFocus: (id: string) => void }) {
  const ver = report.verification;
  const final = ver?.final_verdict ?? report.assessment.verdict;
  const changed = ver && ver.final_verdict !== report.assessment.verdict;
  return <section className="min-w-0 rounded-2xl border border-[#dce7f2] bg-white p-4 shadow-sm">
    <div className="flex items-start justify-between gap-2"><h3 className="text-sm font-bold text-[#10233d]">{label}</h3>{latency != null && latency > 0 && <span className="whitespace-nowrap text-[10px] text-[#9eb2c9]">{latency.toFixed(1)} s</span>}</div>
    <div className="mt-2 flex flex-wrap items-center gap-2"><Verdict value={final} /><span className="rounded-full bg-[#eef3f9] px-2 py-1 text-[11px] font-bold text-[#48658a]">{report.assessment.pattern}</span><span className="rounded-full bg-[#eef3f9] px-2 py-1 text-[11px] font-bold text-[#48658a]">risk {report.assessment.risk_level}</span></div>
    {changed && <p className="mt-2 text-xs text-[#b45309]">Model said {report.assessment.verdict}; the verifier changed it to {ver?.final_verdict}.</p>}
    {ver && <div className="mt-2 flex flex-wrap gap-1">{ver.flags.map((f) => <span key={f} className="rounded bg-[#f5f9fd] px-1.5 py-0.5 text-[10px] font-semibold text-[#607590]">{f.replace(/_/g, ' ')}</span>)}<span className="rounded bg-[#f5f9fd] px-1.5 py-0.5 text-[10px] font-semibold text-[#607590]">citations {ver.citations_valid}/{ver.citations_valid + ver.citations_invalid} valid</span></div>}
    <Claims title="Supporting" claims={report.supporting} focus={focus} onFocus={onFocus} />
    <Claims title="Contradicting" claims={report.contradicting} focus={focus} onFocus={onFocus} />
    {report.missing.length > 0 && <div className="mt-3"><p className="text-xs font-bold uppercase tracking-wide text-[#607590]">Missing</p><ul className="mt-1 list-disc pl-4 text-sm text-[#304a6b]">{report.missing.map((m, i) => <li key={i}>{m}</li>)}</ul></div>}
    <div className="mt-3"><p className="text-xs font-bold uppercase tracking-wide text-[#607590]">Recommended actions</p><ul className="mt-1 list-disc pl-4 text-sm text-[#304a6b]">{report.recommended_actions.map((a, i) => <li key={i}>{a}</li>)}</ul></div>
  </section>;
}

function EvidenceView({ detail, focus, setFocus }: { detail: V3CaseDetail; focus: string; setFocus: (id: string) => void }) {
  const item = detail.case.evidence.find((e) => e.id === focus) ?? detail.case.evidence[0];
  return <Panel title="Case evidence (point in time: only data before the alert)" className="mt-4">
    <div className="flex flex-wrap gap-1">{detail.case.evidence.map((e) => <EvidenceChip key={e.id} id={e.id} active={item?.id === e.id} onClick={() => setFocus(e.id)} />)}</div>
    {item && <div className="mt-3"><p className="text-sm font-bold text-[#10233d]">{item.id} <span className="font-normal text-[#607590]">· {item.kind} · as of {item.as_of}</span></p>
      <pre className="mt-2 max-h-80 overflow-auto rounded-xl bg-[#071a30] p-3 text-[11px] leading-4 text-[#d6e8ff]">{JSON.stringify(item.data, null, 2)}</pre></div>}
  </Panel>;
}

export default function InvestigatorV3Page() {
  const [source, setSource] = useState<V3Source>('dev');
  const [rows, setRows] = useState<V3CaseRow[]>([]);
  const [filter, setFilter] = useState<'all' | 'laundering' | 'legitimate' | 'disagree'>('all');
  const [selected, setSelected] = useState('');
  const [detail, setDetail] = useState<V3CaseDetail | null>(null);
  const [live, setLive] = useState<Record<string, { report: V3Report; latency_s: number }>>({});
  const [focus, setFocus] = useState('');
  const [llmOn, setLlmOn] = useState(false);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');

  useEffect(() => { getV3Status().then((s) => setLlmOn(s.llm_enabled)).catch(() => setLlmOn(false)); }, []);
  useEffect(() => {
    setRows([]); setSelected(''); setDetail(null); setError('');
    getV3Cases(source).then((r) => { setRows(r.items); if (r.items[0]) setSelected(r.items[0].case_id); }).catch((e) => setError(String(e.message || e)));
  }, [source]);
  useEffect(() => {
    if (!selected) return;
    setDetail(null); setLive({}); setFocus('');
    getV3Case(selected).then(setDetail).catch((e) => setError(String(e.message || e)));
  }, [selected]);

  const shownRows = useMemo(() => rows.filter((r) => filter === 'all' || source !== 'dev' ? true
    : filter === 'laundering' ? r.is_laundering : filter === 'legitimate' ? !r.is_laundering : r['llama-dropout'] !== r.rules), [rows, filter, source]);

  const run = async (who: 'rules' | 'llm') => {
    if (!detail) return;
    setBusy(who); setError('');
    try { const r = await runV3(detail.case_id, who); setLive((cur) => ({ ...cur, [`live-${who}`]: r })); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    finally { setBusy(''); }
  };

  const cards = detail ? RUN_ORDER.flatMap((key) => {
    if (key.startsWith('live-')) { const r = live[key]; return r ? [{ key, label: key === 'live-llm' ? 'LLM (live, just now)' : 'Rules (run just now)', report: r.report, latency: r.latency_s }] : []; }
    const e = detail.reports[key]; return e ? [{ key, label: e.label, report: e.report, latency: e.latency_s }] : [];
  }) : [];
  const why = detail ? (cards[0]?.report.why_flagged.detector_explanation ?? []) : [];
  const det = detail?.case.detector as { score?: number; threshold?: number; calibrated_probability?: number } | undefined;
  const alert = detail?.case.alert as Record<string, string | number> | undefined;

  return <PageShell title="Investigator v3" subtitle="Point-in-time cases, cited reports and verifier checks. Compare the rules investigator with the fine-tuned Llama models."
    action={<div className="flex gap-2">{(['dev', 'replay'] as V3Source[]).map((s) => <button key={s} onClick={() => setSource(s)} className={`rounded-xl px-4 py-2 text-sm font-bold ${source === s ? 'bg-[#0877ff] text-white' : 'border border-[#c9d9ea] bg-white text-[#0877ff]'}`}>{s === 'dev' ? 'Dev cases (400, labelled)' : 'Live replay alerts'}</button>)}</div>}>
    {error && <p className="mb-3 rounded-xl bg-[#fff7e3] p-3 text-sm text-[#b45309]">{error}</p>}
    <div className="grid gap-4 xl:grid-cols-[minmax(430px,1fr)_2fr]">
      <Panel title={source === 'dev' ? `Dev cases (${shownRows.length})` : `Replay alerts (${shownRows.length}) · test period, labels hidden`}>
        {source === 'dev' && <div className="mb-3 flex flex-wrap gap-1">{(['all', 'laundering', 'legitimate', 'disagree'] as const).map((f) => <button key={f} onClick={() => setFilter(f)} className={`rounded-lg px-2.5 py-1 text-xs font-bold ${filter === f ? 'bg-[#10233d] text-white' : 'bg-[#eef3f9] text-[#48658a]'}`}>{f === 'disagree' ? 'Llama ≠ rules' : f}</button>)}</div>}
        <div className="max-h-[70vh] overflow-auto"><table className="w-full text-left text-xs"><thead className="sticky top-0 bg-white text-[10px] uppercase text-[#607590]"><tr><th className="py-2">Time</th><th className="pr-2">Score</th>{source === 'dev' && <th>Truth</th>}<th>Rules</th>{source === 'dev' && <th>Llama</th>}</tr></thead>
          <tbody>{shownRows.map((r) => <tr key={r.case_id} onClick={() => setSelected(r.case_id)} className={`cursor-pointer border-t border-[#eef3f9] ${selected === r.case_id ? 'bg-[#eaf3ff]' : 'hover:bg-[#f5f9fd]'}`}>
            <td className="py-2 pr-2"><div className="whitespace-nowrap font-semibold text-[#10233d]">{r.as_of.replace('T', ' ').slice(5, 16)}</div><div className="max-w-[105px] truncate text-[10px] text-[#9eb2c9]">{r.amount.toLocaleString()} {r.currency} · {r.format}</div></td>
            <td className="pr-2 font-mono">{r.score.toFixed(3)}</td>
            {source === 'dev' && <td className="pr-2">{r.is_laundering ? <span className="font-bold text-[#d92d4b]">laundering</span> : <span className="font-bold text-[#059669]">legit</span>}</td>}
            <td className="pr-2"><Verdict value={r.rules} small /></td>
            {source === 'dev' && <td><Verdict value={r['llama-dropout']} small /></td>}
          </tr>)}</tbody></table></div>
      </Panel>
      <div className="min-w-0">
        {!detail ? <Panel><p className="text-sm text-[#607590]">{selected ? 'Loading case…' : 'Select a case.'}</p></Panel> : <>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Case" value={detail.case_id} detail={`${String(alert?.from_account)} → ${String(alert?.to_account)}`} tone="blue" />
            <Stat label="Payment" value={`${Number(alert?.amount_paid ?? 0).toLocaleString()} ${String(alert?.payment_currency ?? '')}`} detail={`${String(alert?.payment_format)} · ${String(alert?.time).replace('T', ' ')}`} tone="purple" />
            <Stat label="Detector (M4)" value={Number(det?.score ?? 0).toFixed(3)} detail={`threshold ${Number(det?.threshold ?? 0).toFixed(3)}${det?.calibrated_probability != null ? ` · calibrated ${(Number(det.calibrated_probability) * 100).toFixed(0)}%` : ''}`} tone="orange" />
            {detail.label ? <Stat label="Ground truth (dev only)" value={detail.label.is_laundering ? 'Laundering' : 'Legitimate'} detail={`${detail.label.is_laundering ? `pattern ${(detail.label.pattern ?? 'undocumented').replace(/_/g, ' ')} · ` : ''}rubric: ${detail.label.target_verdict.replace(/_/g, ' ').toLowerCase()} (${detail.label.rubric_reason})`} tone={detail.label.is_laundering ? 'red' : 'green'} />
              : <Stat label="Ground truth" value="Hidden" detail="Test period: labels are not shown" tone="green" />}
          </div>
          <Panel title="Why the detector flagged it (SHAP, computed by code)" className="mt-4"><ul className="grid gap-2 md:grid-cols-2">{why.map((w) => <li key={w.feature} className="flex items-center justify-between gap-3 rounded-xl border border-[#dce7f2] px-3 py-2 text-sm text-[#304a6b]"><span>{w.plain}</span><span className={`font-mono text-xs ${w.shap >= 0 ? 'text-[#d92d4b]' : 'text-[#059669]'}`}>{w.shap >= 0 ? '+' : ''}{w.shap.toFixed(2)}</span></li>)}</ul></Panel>
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <button onClick={() => void run('rules')} disabled={Boolean(busy)} className="rounded-xl border border-[#c9d9ea] bg-white px-4 py-2 text-sm font-bold text-[#0877ff] disabled:opacity-50">{busy === 'rules' ? 'Running…' : 'Run rules now'}</button>
            <button onClick={() => void run('llm')} disabled={Boolean(busy) || !llmOn} title={llmOn ? '' : 'Start the Modal endpoint and set V3_LLM_BACKEND to enable'} className="rounded-xl bg-[#0877ff] px-4 py-2 text-sm font-bold text-white disabled:opacity-40">{busy === 'llm' ? 'Llama is investigating…' : 'Run Llama live'}</button>
            {!llmOn && <span className="text-xs text-[#607590]">Live Llama is off (GPU endpoint not running). Saved Llama reports are shown for dev cases.</span>}
          </div>
          <div className={`mt-4 grid gap-4 ${cards.length >= 3 ? 'xl:grid-cols-3' : cards.length === 2 ? 'lg:grid-cols-2' : ''}`}>{cards.map((c) => <ReportCard key={c.key} label={c.label} report={c.report} latency={c.latency} focus={focus} onFocus={setFocus} />)}</div>
          <EvidenceView detail={detail} focus={focus} setFocus={setFocus} />
        </>}
      </div>
    </div>
  </PageShell>;
}
