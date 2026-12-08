import { useEffect, useMemo, useState } from 'react';
import dashboardData from '../data/dashboard.json';
import PageShell, { Panel, Stat } from '../components/PageShell';
import { go } from '../state';
import { getV3Queue, lookupV3ReplayCase, type V3QueueRow } from '../data/v3';
import { getLiveAlerts, getLivePredictions, getOtherTypes, type LivePrediction } from '../data/live';

const money = (row: object) => { const x = row as Record<string, unknown>; return `${Number(x['Amount Paid']).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ${x['Payment Currency'] ?? ''}`.trim(); };
// A Live demo case (Cases -> Live demo) as a row of this table; its id opens that same case.
const demoRow = (r: V3QueueRow, threshold: number): LivePrediction => ({ case_id: r.case_id, Timestamp: r.as_of, src_acct: String(r.from), dst_acct: String(r.to), 'Amount Paid': Number(r.amount), 'Payment Currency': String(r.currency), 'Payment Format': String(r.format),
  xgboost_score: r.score, fraud_probability: r.score, risk_level: '', prediction: 'SUSPICIOUS', source: 'live demo case', investigatable: true, review_threshold: threshold, red_checks: r.unusual });
const caseOf = (row: object) => { const id = String((row as LivePrediction).case_id ?? ''); return /^(live_|val_|test_)/.test(id) ? id : ''; };
// The dataset has no time zone; its clock is shown as Pacific, not shifted, so it matches the evidence and Ask answers.
const when = (t: unknown) => String(t ?? '').replace('T', ' ').slice(0, 16);
type Tx = (typeof dashboardData.transactions)[number];

export default function TransactionsPage() {
  const [query, setQuery] = useState('');
  const [format, setFormat] = useState('All');
  const [evaluationMode, setEvaluationMode] = useState(false);
  const [selected, setSelected] = useState<Tx | LivePrediction | null>(null);
  const [liveRows, setLiveRows] = useState<LivePrediction[]>([]);
  const [demoRows, setDemoRows] = useState<LivePrediction[]>([]);
  const [otherRows, setOtherRows] = useState<LivePrediction[]>([]);
  const [list, setList] = useState<'live' | 'replay'>('live');
  const [liveError, setLiveError] = useState('');
  const [alertCount, setAlertCount] = useState(0);
  const [reviewThreshold, setReviewThreshold] = useState<number | null>(null);

  useEffect(() => {
    getOtherTypes().then((r) => setOtherRows(r.items)).catch(() => undefined); // payments of other types, not flagged
    // Alert queue first, then recent stream rows for context.
    Promise.all([getLiveAlerts(100), getLivePredictions(50)])
      .then(([alerts, recent]) => {
        const seen = new Set(alerts.items.map((row) => row.case_id));
        setLiveRows([...alerts.items, ...recent.items.filter((row) => !seen.has(row.case_id))]);
        setAlertCount(alerts.items.length);
        setReviewThreshold(alerts.review_threshold);
        return getV3Queue('live').then((q) => setDemoRows(q.items.map((x) => demoRow(x, alerts.review_threshold)))).catch(() => setList('replay')); // no case files: keep the replay list
      })
      .catch((error) => setLiveError(error instanceof Error ? error.message : 'Live transaction feed unavailable'));
  }, []);

  // suspicious first, in queue order, then the payments that were not flagged, highest score first
  const mixed = useMemo(() => [...demoRows, ...[...otherRows].sort((a, b) => Number(b.xgboost_score) - Number(a.xgboost_score))], [demoRows, otherRows]);
  const demo = list === 'live' && demoRows.length > 0;
  const sourceRows = demo ? mixed : liveRows.length ? liveRows : dashboardData.transactions;
  const formats = [...new Set(sourceRows.map((row) => String(row['Payment Format'])))];
  const filtered = useMemo(() => sourceRows.filter((row) => {
    const text = `${row.src_acct} ${row.dst_acct} ${row.Timestamp} ${when(row.Timestamp)} ${caseOf(row)}`.toLowerCase();
    return (!query || text.includes(query.toLowerCase())) && (format === 'All' || row['Payment Format'] === format);
  }), [format, query, liveRows, demoRows, otherRows, list]);

  const queueNo = useMemo(() => new Map(demoRows.map((r, i) => [String(r.case_id), i + 1])), [demoRows]);
  const scoreOf = (row: Record<string, unknown>) => Number(row.xgboost_score);
  const thresholdOf = (row: Record<string, unknown>) => Number(row.review_threshold ?? 0.3);
  const liveCase = (row: Tx | LivePrediction) => row as LivePrediction;

  const openInvestigation = async (row: Tx | LivePrediction) => {
    const raw = row as Record<string, unknown>;
    let caseId = String(raw.case_id || `live-${String(raw.Timestamp || '').replace(/[: ]/g, '')}`);

    // The live API's generated id is not the v3 artifact id. Resolve the exact
    // point-in-time case before entering the shared case workflow.
    if (raw.source === 'replayed test transaction') {
      try {
        const match = await lookupV3ReplayCase({
          Timestamp: String(raw.Timestamp),
          src_acct: String(raw.src_acct),
          dst_acct: String(raw.dst_acct),
          amount: Number(raw['Amount Paid']),
        });
        if (match.case_id) caseId = match.case_id;
      } catch {
        // The legacy live investigator remains the safe fallback for unmatched rows.
      }
    }

    go('llm', row, String(raw.src_acct || ''), caseId);
  };

  return <PageShell title="Suspicious Transactions" subtitle="Review scored activity and open the selected alert in the case workflow.">
    <div className="flex flex-wrap gap-3 rounded-2xl border border-[#dce7f2] bg-white p-4">
      <label className="flex min-w-[280px] flex-1 flex-col gap-1 text-xs font-semibold text-[#607590]">Search<input value={query} onChange={(e) => setQuery(e.target.value)} className="mt-1 h-10 rounded-xl border border-[#c9d9ea] px-3 text-sm font-normal outline-none focus:border-[#0877ff]" placeholder="Case ID, account ID or timestamp" /></label>
      <label className="flex w-44 flex-col gap-1 text-xs font-semibold text-[#607590]">Payment format<select value={format} onChange={(e) => setFormat(e.target.value)} className="mt-1 h-10 rounded-xl border border-[#c9d9ea] bg-white px-2 text-sm font-normal"><option>All</option>{formats.map((item) => <option key={item}>{item}</option>)}</select></label>
      <label className="flex items-end gap-2 pb-2 text-xs text-[#607590]"><input type="checkbox" checked={evaluationMode} onChange={(e) => setEvaluationMode(e.target.checked)} /> Evaluation mode</label>
    </div>
    <div className="mt-4 grid gap-4 sm:grid-cols-3"><Stat label="Rows in review" value={String(filtered.length)} detail={demo ? undefined : liveRows.length ? 'Live replay window' : 'Saved preview'} /><Stat label="Alerts in replay window" value={liveRows.length ? String(alertCount) : '—'} detail={reviewThreshold !== null ? `Score ≥ ${reviewThreshold.toFixed(3)} (threshold chosen on validation)` : 'Threshold unavailable'} tone="green" /><Stat label="Source" value={demo ? 'Live demo' : liveRows.length ? 'Live API replay' : 'Snapshot fallback'} detail={liveError || 'M4 pattern-feature XGBoost (deployed)'} tone="purple" /></div>
    <Panel title="Transaction review queue" className="mt-4">
      <div className="overflow-x-auto"><table className="w-full min-w-[1080px] text-left text-xs"><thead className="bg-[#f4f8fc] text-[#607590]"><tr>{['Case / payment ID', 'Time (PT)', 'From account', 'To account', 'Amount', 'Format', 'Risk signal', 'Action'].map((head) => <th key={head} className="px-3 py-3">{head}</th>)}{demo && <th className="px-3 py-3">Normal vs now</th>}{evaluationMode && <th className="px-3 py-3">Ground truth</th>}</tr></thead><tbody>{filtered.map((row, index) => {
        const score = scoreOf(row as Record<string, unknown>);
        const live = liveCase(row);
        const suspicious = Number.isFinite(score) && score >= thresholdOf(row as Record<string, unknown>);
        return <tr key={`${row.Timestamp}-${row.src_acct}-${index}`} className="cursor-pointer border-b border-[#dce7f2] hover:bg-[#f8fbff]" onClick={() => setSelected(row)}><td className="px-3 py-3">{caseOf(row) ? <><span className="block font-mono font-bold text-[#10233d]">{caseOf(row)}</span>{queueNo.has(caseOf(row)) && <span className="text-[10px] text-[#607590]">#{queueNo.get(caseOf(row))} in queue</span>}{demo && !queueNo.has(caseOf(row)) && <span className="text-[10px] text-[#607590]">not flagged</span>}</> : <span className="text-[#9eb2c9]">—</span>}</td><td className="whitespace-nowrap px-3 py-3">{when(row.Timestamp)}</td><td className="px-3 py-3 font-mono">{row.src_acct}</td><td className="px-3 py-3 font-mono">{row.dst_acct}</td><td className="px-3 py-3">{money(row)}</td><td className="px-3 py-3">{row['Payment Format']}</td><td className="px-3 py-3"><span className={`font-bold ${suspicious ? 'text-[#f0445e]' : 'text-[#10b981]'}`}>{Number.isFinite(score) ? `${score.toFixed(3)} · ${suspicious ? 'SUSPICIOUS' : 'LEGITIMATE'}` : 'Not in snapshot'}</span></td><td className="px-3 py-3"><button onClick={(e) => { e.stopPropagation(); setSelected(row); }} className="font-bold text-[#0877ff]">{suspicious ? 'Investigate' : 'View details'}</button></td>{demo && <td className="px-3 py-3 font-bold text-[#c81e3a]">{live.red_checks != null ? `${live.red_checks} red checks` : <span className="font-normal text-[#9eb2c9]">—</span>}</td>}{evaluationMode && <td className="px-3 py-3">{demo ? 'Hidden for the demo' : Number((row as Record<string, unknown>)['Is Laundering']) === 1 ? 'SUSPICIOUS' : 'LEGITIMATE'}</td>}</tr>;
      })}</tbody></table></div>
    </Panel>
    {selected && <div className="fixed inset-0 z-30 bg-[#071a30]/30 p-4" onClick={() => setSelected(null)}><div className="ml-auto h-full max-w-xl overflow-auto rounded-2xl bg-white p-6 shadow-2xl" onClick={(e) => e.stopPropagation()}><div className="flex items-start justify-between"><div><p className="text-xs font-bold uppercase tracking-wide text-[#607590]">Transaction detail</p><h2 className="mt-1 text-xl font-extrabold">{selected.src_acct} → {selected.dst_acct}</h2></div><button onClick={() => setSelected(null)} className="text-2xl text-[#607590]">×</button></div><dl className="mt-6 grid grid-cols-2 gap-4 text-sm"><Detail label="Time" value={`${when(selected.Timestamp)} PT`} /><Detail label="Amount" value={money(selected)} /><Detail label="Payment format" value={String(selected['Payment Format'])} /><Detail label="Source" value={demo ? (queueNo.has(caseOf(selected)) ? 'Past XGBoost alert' : 'Scored payment, not flagged') : liveRows.length ? 'Live API replay' : 'Saved pipeline snapshot'} /></dl><div className="mt-6 flex flex-wrap gap-2"><button onClick={() => go('graph', selected, String(selected.src_acct))} className="rounded-xl bg-[#0877ff] px-4 py-2 text-sm font-bold text-white">View sender network</button><button onClick={() => go('graph', selected, String(selected.dst_acct))} className="rounded-xl border border-[#c9d9ea] px-4 py-2 text-sm font-bold text-[#0877ff]">View receiver network</button>{scoreOf(selected as Record<string, unknown>) >= thresholdOf(selected as Record<string, unknown>) && <button onClick={() => void openInvestigation(selected)} className="rounded-xl border border-[#c9d9ea] px-4 py-2 text-sm font-bold text-[#0877ff]">Open case review</button>}</div></div></div>}
  </PageShell>;
}

function Detail({ label, value }: { label: string; value: string }) { return <div><dt className="text-xs text-[#607590]">{label}</dt><dd className="mt-1 break-all font-semibold">{value}</dd></div>; }
