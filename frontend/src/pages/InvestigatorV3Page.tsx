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
const PRIMARY_RUN = 'llama-dropout';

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

const TYPOLOGY: Record<string, string> = {
  FAN_IN: 'many accounts concentrating funds into one receiver',
  FAN_OUT: 'one sender distributing funds to multiple recipients',
  CYCLE: 'circular movement of funds back through the network',
  STACK: 'multi-hop movement through intermediary accounts',
  SCATTER_GATHER: 'funds dispersed across accounts and later reconverged',
  GATHER_SCATTER: 'funds collected at a hub and redistributed onward',
  BIPARTITE: 'many-to-many transfer relationships between account groups',
  RANDOM: 'no single structured laundering typology established',
  NONE: 'no specific laundering typology established',
  EMERGING_UNKNOWN: 'an emerging or currently unclassified pattern',
};

function evidenceData(detail: V3CaseDetail, id: string): Record<string, any> {
  return (detail.case.evidence.find((e) => e.id === id)?.data ?? {}) as Record<string, any>;
}

function SimpleSummary({ report, detail }: { report: V3Report; detail: V3CaseDetail }) {
  const pattern = report.assessment.pattern.toUpperCase();
  const alert = evidenceData(detail, 'ev_alert');
  const counterparties = evidenceData(detail, 'ev_counterparties');
  const senderHistory = evidenceData(detail, 'ev_sender_history');
  const receiverHistory = evidenceData(detail, 'ev_receiver_history');
  const peer = evidenceData(detail, 'ev_peer');
  const flowIn = evidenceData(detail, 'ev_flow_in');
  const flowOut = evidenceData(detail, 'ev_flow_out');
  const cycle = evidenceData(detail, 'ev_cycle');
  const points: string[] = [];
  const pointKeys = new Set<string>();
  const addPoint = (point: string) => {
    const key = point.toLowerCase()
      .replace(/different|distinct/g, 'many')
      .replace(/account\(s\)|accounts?/g, 'account')
      .replace(/\s+/g, ' ')
      .trim();
    if (!pointKeys.has(key)) {
      pointKeys.add(key);
      points.push(point);
    }
  };

  if (alert.from_account && alert.to_account && alert.amount_paid != null) {
    addPoint(`${alert.from_account} sent ${Number(alert.amount_paid).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${alert.payment_currency ?? ''} to ${alert.to_account} via ${alert.payment_format ?? 'an unknown format'}.`.replace('  ', ' '));
  }

  // Compare the alert with historical account behaviour. These values come from
  // point-in-time evidence and are intentionally shown as context, not proof.
  if (peer.alert_amount != null && peer.sender_same_currency_payments > 0 && peer.sender_mean_amount != null) {
    const median = peer.sender_median_amount != null ? ` (median ${Number(peer.sender_median_amount).toLocaleString(undefined, { maximumFractionDigits: 2 })})` : '';
    const percentile = peer.alert_percentile_in_sender_history != null
      ? `; above ${Number(peer.alert_percentile_in_sender_history).toFixed(0)}% of prior payments`
      : '';
    addPoint(`The alert amount was ${Number(peer.alert_amount).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${peer.currency ?? ''}; the sender's prior same-currency payments averaged ${Number(peer.sender_mean_amount).toLocaleString(undefined, { maximumFractionDigits: 2 })}${median} across ${peer.sender_same_currency_payments} payment(s)${percentile}.`.replace('  ', ' '));
  } else if (peer.alert_amount != null && peer.receiver_same_currency_received > 0 && peer.receiver_mean_amount != null) {
    addPoint(`The alert amount was ${Number(peer.alert_amount).toLocaleString(undefined, { maximumFractionDigits: 2 })} ${peer.currency ?? ''}; the receiver's prior same-currency receipts averaged ${Number(peer.receiver_mean_amount).toLocaleString(undefined, { maximumFractionDigits: 2 })} across ${peer.receiver_same_currency_received} receipt(s).`.replace('  ', ' '));
  }

  if (pattern === 'FAN_OUT' && counterparties.sender_paid?.distinct_7d != null) {
    addPoint(`Before the alert, the sender paid ${counterparties.sender_paid.distinct_7d} distinct account(s) in the previous 7 days.`);
  } else if (pattern === 'FAN_IN' && counterparties.receiver_paid_by?.distinct_7d != null) {
    addPoint(`Before the alert, the receiver was paid by ${counterparties.receiver_paid_by.distinct_7d} distinct account(s) in the previous 7 days.`);
  } else if (pattern === 'CYCLE' && cycle.closes_cycle) {
    addPoint('The historical graph contains a path that returns funds to the originating account.');
  } else if ((pattern === 'SCATTER_GATHER' || pattern === 'STACK') && flowIn.paths) {
    addPoint(`The historical graph contains ${flowIn.paths} incoming path(s) through ${flowIn.intermediaries ?? 0} intermediary account(s).`);
  } else if (pattern === 'GATHER_SCATTER' && flowOut.first_hop_recipients != null) {
    addPoint(`The selected account has onward transfers to ${flowOut.first_hop_recipients} first-hop recipient(s).`);
  } else if (senderHistory.sent?.last_7d != null || receiverHistory.received?.last_7d != null) {
    addPoint(`Before the alert, the sender had ${senderHistory.sent?.last_7d ?? 0} outgoing and the receiver had ${receiverHistory.received?.last_7d ?? 0} incoming transaction(s) in the previous 7 days.`);
  }

  // The visible summary is intentionally about observed financial behaviour.
  // Detector/SHAP factors stay in the collapsed technical report below.
  const factualClaims = [
    ...report.why_flagged.behavioral_explanation,
    ...report.supporting,
  ]
    .map((x) => x.claim)
    .filter((x) => x && !/hypothesis|corroborat|proven|review the|investigat|xgboost|detector|score/i.test(x));
  for (const claim of factualClaims) {
    if (points.length >= 3) break;
    addPoint(claim);
  }
  if (!points.length) points.push('No additional transaction-level behavior was available in the retrieved case evidence.');

  const limitations = [
    ...report.contradicting.map((x) => x.claim),
    ...report.missing,
  ].filter((x) => x && !/hypothesis|corroborat|proven|review the|investigat/i.test(x));
  const action = report.recommended_actions.find(Boolean);
  const finalVerdict = report.verification?.final_verdict ?? report.assessment.verdict;

  return <Panel title="Investigation summary" className="mt-4">
    <ul className="space-y-2 text-sm leading-5 text-[#304a6b]">
      <li>• <strong>Investigation conclusion:</strong> {finalVerdict.replace(/_/g, ' ').toLowerCase()}; the available evidence is consistent with a {pattern.replace(/_/g, ' ')} pattern ({TYPOLOGY[pattern] ?? 'pattern classification returned by the investigator'}).</li>
      {points.slice(0, 4).map((point, i) => <li key={`${point}-${i}`}>• {point}</li>)}
      {limitations.slice(0, 1).map((point, i) => <li key={`limit-${i}`}>• <strong>Evidence limitation:</strong> {point}</li>)}
      {action && <li>• <strong>Next analyst action:</strong> {action}</li>}
    </ul>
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

  const det = detail?.case.detector as { score?: number; threshold?: number; calibrated_probability?: number } | undefined;
  const alert = detail?.case.alert as Record<string, string | number> | undefined;

  const savedPrimary = detail?.reports[PRIMARY_RUN];
  const liveReport = live['live-llm'];
  const primary = liveReport?.report ?? savedPrimary?.report;
  const primaryLabel = liveReport ? 'Live LLM report' : savedPrimary?.label ?? 'Saved v3 report (validation reference)';

  return <PageShell title="LLM Investigator" subtitle="Run the selected point-in-time case through the fine-tuned Llama v3 investigator and review a concise, evidence-backed explanation."
    action={<div className="flex gap-2">{(['dev', 'replay'] as V3Source[]).map((s) => <button key={s} onClick={() => setSource(s)} className={`rounded-xl px-4 py-2 text-sm font-bold ${source === s ? 'bg-[#0877ff] text-white' : 'border border-[#c9d9ea] bg-white text-[#0877ff]'}`}>{s === 'dev' ? 'Dev cases (400, labelled)' : 'Live replay alerts'}</button>)}</div>}>
    {error && <p className="mb-3 rounded-xl bg-[#fff7e3] p-3 text-sm text-[#b45309]">{error}</p>}
    <div className="grid gap-4 xl:grid-cols-[minmax(430px,1fr)_2fr]">
      <Panel title={source === 'dev' ? `Dev cases (${shownRows.length})` : `Replay alerts (${shownRows.length}) · test period, labels hidden`}>
        {source === 'dev' && <div className="mb-3 flex flex-wrap gap-1">{(['all', 'laundering', 'legitimate', 'disagree'] as const).map((f) => <button key={f} onClick={() => setFilter(f)} className={`rounded-lg px-2.5 py-1 text-xs font-bold ${filter === f ? 'bg-[#10233d] text-white' : 'bg-[#eef3f9] text-[#48658a]'}`}>{f === 'disagree' ? 'Llama ≠ rules' : f}</button>)}</div>}
        <div className="max-h-[70vh] overflow-auto"><table className="w-full text-left text-xs"><thead className="sticky top-0 bg-white text-[10px] uppercase text-[#607590]"><tr><th className="py-2">Case</th><th className="pr-2">Score</th>{source === 'dev' && <th>Truth</th>}<th>Rules</th>{source === 'dev' && <th>Llama</th>}</tr></thead>
          <tbody>{shownRows.map((r) => <tr key={r.case_id} onClick={() => setSelected(r.case_id)} className={`cursor-pointer border-t border-[#eef3f9] ${selected === r.case_id ? 'bg-[#eaf3ff]' : 'hover:bg-[#f5f9fd]'}`}>
            <td className="py-2 pr-2"><div className="max-w-[155px] truncate whitespace-nowrap font-semibold text-[#10233d]">{r.case_id}</div><div className="whitespace-nowrap text-[10px] text-[#9eb2c9]">{r.as_of.replace('T', ' ').slice(5, 16)}</div><div className="max-w-[155px] truncate text-[10px] text-[#9eb2c9]">{r.amount.toLocaleString()} {r.currency} · {r.format}</div></td>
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
          <div className="mt-4 flex flex-wrap items-center gap-2">
            <button onClick={() => void run('llm')} disabled={Boolean(busy) || !llmOn} title={llmOn ? '' : 'Start the configured Llama GPU endpoint and set V3_LLM_BACKEND to enable'} className="rounded-xl bg-[#0877ff] px-4 py-2 text-sm font-bold text-white disabled:opacity-40">{busy === 'llm' ? 'Running live LLM…' : 'Run live LLM report'}</button>
            {!llmOn && <span className="text-xs text-[#607590]">Live LLM is off. Start the configured GPU endpoint to enable this button; the saved v3 report below is validation output only.</span>}
          </div>
          {primary && <>
            <div className="mt-4 flex items-center justify-between gap-3"><h2 className="text-lg font-extrabold text-[#10233d]">{primaryLabel}</h2><span className={`rounded-full px-3 py-1 text-xs font-bold ${liveReport ? 'bg-[#e9fbf4] text-[#059669]' : 'bg-[#eef3f9] text-[#607590]'}`}>{liveReport ? 'Fresh model response' : 'Reference output'}</span></div>
            <SimpleSummary report={primary} detail={detail} />
            <details className="mt-4 rounded-2xl border border-[#dce7f2] bg-white p-4 text-sm text-[#304a6b]"><summary className="cursor-pointer font-bold text-[#10233d]">Technical report details</summary><div className="mt-3"><ReportCard label={primaryLabel} report={primary} latency={liveReport?.latency_s ?? savedPrimary?.latency_s ?? null} focus={focus} onFocus={setFocus} /></div></details>
          </>}
          <EvidenceView detail={detail} focus={focus} setFocus={setFocus} />
        </>}
      </div>
    </div>
  </PageShell>;
}
