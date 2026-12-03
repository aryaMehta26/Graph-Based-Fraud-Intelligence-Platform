import { useEffect, useMemo, useState } from 'react';
import dashboardData from '../data/dashboard.json';
import CaseNetwork from '../components/CaseNetwork';
import PageShell, { Panel, Stat } from '../components/PageShell';
import { go, loadAccount, loadTransaction, type SelectedTransaction } from '../state';
import { getLiveGraph } from '../data/live';
import { getV3Account, getV3Queue, getV3WorkCase, type V3Account, type V3Net, type V3WorkCase } from '../data/v3';

type Payment = { from: string; to: string; amount: number | null; currency: string; format: string; time: string };
const CASE_RE = /^(live_|val_|test_)/;
const when = (t: string) => String(t ?? '').replace('T', ' ').slice(0, 16);
const money = (p: Payment) => p.amount == null ? '—' : `${Number(p.amount).toLocaleString()} ${p.currency}`.trim();

// the selected account in the middle, who paid it on the left, whom it paid on the right, both ways below
function accountNet(id: string, payments: Payment[]): V3Net {
  const inn = new Set(payments.filter((p) => p.to === id && p.from !== id).map((p) => p.from)), out = new Set(payments.filter((p) => p.from === id && p.to !== id).map((p) => p.to));
  const both = [...inn].filter((x) => out.has(x)).slice(0, 4);
  const left = [...inn].filter((x) => !out.has(x)).slice(0, 6), right = [...out].filter((x) => !inn.has(x)).slice(0, 6);
  const shown = new Set([...both, ...left, ...right]), seen = new Set<string>();
  return {
    nodes: [{ id, role: 'account' }, ...left.map((x) => ({ id: x, role: 'paid_it' })), ...right.map((x) => ({ id: x, role: 'it_paid' })), ...both.map((x) => ({ id: x, role: 'both' }))],
    edges: payments.filter((p) => { const k = `${p.from}>${p.to}`; if (!shown.has(p.from === id ? p.to : p.from) || seen.has(k)) return false; seen.add(k); return true; })
      .map((p) => ({ from: p.from, to: p.to, amount: p.amount ?? 0, currency: p.currency, time: p.time, evidence_id: `${p.from}>${p.to}` })),
  };
}

export default function GraphPage() {
  const tx = useMemo(() => loadTransaction(), []);
  const [c, setC] = useState<V3WorkCase | null>(null);
  const [query, setQuery] = useState('');
  const [account, setAccount] = useState('');
  const [profile, setProfile] = useState<V3Account | null>(null);
  const [payments, setPayments] = useState<Payment[]>([]);
  const [focus, setFocus] = useState('');
  const [note, setNote] = useState('');
  const [error, setError] = useState('');

  const openAccount = async (id: string, from: V3WorkCase | null = c) => {
    if (!id) return;
    setAccount(id); setError('');
    try {
      if (from) { // the full history strictly before this alert
        const a = await getV3Account(from.case_id, id);
        setProfile(a); setNote(a.note ?? '');
        setPayments((a.recent ?? []).map((t) => ({ from: t.direction === 'sent' ? id : t.counterparty, to: t.direction === 'sent' ? t.counterparty : id, amount: t.amount, currency: t.currency, format: t.format, time: t.time })));
        return;
      }
      const g = await getLiveGraph(id, tx?.Timestamp ? String(tx.Timestamp) : undefined);
      setProfile(null); setNote(g.source ? `Source: ${g.source}` : '');
      setPayments(((g.edges || []) as unknown as Record<string, unknown>[]).map((e) => ({ from: String(e.src_acct), to: String(e.dst_acct), amount: e.amount == null ? null : Number(e.amount), currency: String(e.currency ?? ''), format: String(e.payment_format ?? ''), time: String(e.timestamp ?? '') })).sort((x, y) => y.time.localeCompare(x.time)));
    } catch (e) { setProfile(null); setPayments([]); setError(`Could not load ${id}. ${e instanceof Error ? e.message : String(e)}`); }
  };
  const openCase = async (id: string, wanted = '') => {
    setError('');
    try {
      const next = await getV3WorkCase(id.startsWith('test_') ? `live_${id}` : id);
      setC(next); setFocus('');
      await openAccount(wanted || String(next.case.alert.from_account), next);
    } catch (e) { setError(`Could not open case ${id}. ${e instanceof Error ? e.message : String(e)}`); }
  };
  useEffect(() => {
    const id = String(tx?.case_id ?? ''), acc = loadAccount();
    if (CASE_RE.test(id) && tx?.investigatable !== false) void openCase(id, acc); // payments that were not flagged have an ID but no case
    else if (tx) void openAccount(acc || String(tx.src_acct ?? ''), null);
    else getV3Queue('live').then((q) => q.items[0] ? openCase(q.items[0].case_id) : openAccount(String(dashboardData.accounts[0]?.account_id || ''), null)).catch(() => openAccount(String(dashboardData.accounts[0]?.account_id || ''), null));
  }, []);
  const search = () => { const q = query.trim(); if (CASE_RE.test(q)) void openCase(q); else void openAccount(q.toUpperCase()); };

  const net = useMemo(() => accountNet(account, payments), [account, payments]);
  const a = c?.case.alert;
  const role = c?.view.accounts.find((x) => x.account === account)?.role_text;
  const sent = payments.filter((p) => p.from === account), got = payments.filter((p) => p.to === account);
  return <PageShell title="Account & Network Analysis" subtitle="Who paid whom around an alert. Nothing after the selected payment is shown.">
    <form className="flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); search(); }}><input value={query} onChange={(e) => setQuery(e.target.value)} className="h-11 min-w-[280px] flex-1 rounded-xl border border-[#c9d9ea] bg-white px-4 text-sm" placeholder="Enter a case ID or account ID" /><button className="rounded-xl bg-[#0877ff] px-5 text-sm font-bold text-white">Load</button></form>
    {error && <div className="mt-3 rounded-xl border border-[#fed7aa] bg-[#fff7e3] p-3 text-sm text-[#b45309]">{error}</div>}
    {c && a && <Panel title={`Case network · ${a.from_account} → ${a.to_account}`} className="mt-4">
      <div className="-mt-2 mb-3 flex flex-wrap items-center justify-between gap-3 text-xs text-[#607590]"><span><span className="font-mono font-bold text-[#10233d]">{c.case_id}</span> · {Number(a.amount_paid).toLocaleString()} {String(a.payment_currency)} · {String(a.payment_format)} · {when(String(a.time))}</span>
        <button onClick={() => go('cases', tx, account, c.case_id)} className="rounded-xl bg-[#0877ff] px-3 py-2 text-xs font-bold text-white">Open case</button></div>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_300px]"><div><CaseNetwork net={c.view.network} focus={focus} onFocus={setFocus} onAccount={(id) => void openAccount(id)} /><p className="mt-1 text-xs text-[#607590]">Red line: the alert payment. Click an account to see its own network below, or a line to highlight its evidence.</p></div>
        <ul className="max-h-[420px] space-y-1.5 overflow-auto text-xs">{c.view.network.edges.map((e, i) => <li key={i} className={`rounded-md border border-[#eef3f9] px-2 py-1 ${focus === e.evidence_id ? 'bg-[#eaf3ff]' : ''}`}><span className="font-mono font-semibold">{e.from} → {e.to}</span><br /><span className="text-[#607590]">{e.amount != null ? Number(e.amount).toLocaleString() : ''} {e.currency} · {when(e.time)}</span></li>)}</ul></div>
    </Panel>}
    <div className="mt-4 grid gap-4 xl:grid-cols-[1.5fr_1fr]">
      <Panel title={`Account network · ${account || '…'}`}>{payments.length ? <CaseNetwork net={net} focus={focus} onFocus={setFocus} onAccount={(id) => void openAccount(id)} /> : <p className="text-sm text-[#607590]">{account ? 'No payments to draw for this account.' : 'Loading…'}</p>}
        <p className="mt-1 text-xs text-[#607590]">Left: paid this account. Right: paid by it. Below: both ways. From its latest {payments.length} payments, up to 16 accounts.</p></Panel>
      <Panel title={`Account details · ${account || '…'}`}>{role && <p className="-mt-2 mb-3 text-sm text-[#607590]">{role}</p>}
        <div className="grid gap-3 sm:grid-cols-2"><Stat label="Payments sent" value={Number(profile?.sent?.total ?? sent.length).toLocaleString()} tone="red" /><Stat label="Payments received" value={Number(profile?.received?.total ?? got.length).toLocaleString()} tone="green" />
          <Stat label="Accounts it paid" value={Number(profile?.sent ? profile.sent.counterparties ?? 0 : new Set(sent.map((p) => p.to)).size).toLocaleString()} /><Stat label="Accounts that paid it" value={Number(profile?.received ? profile.received.counterparties ?? 0 : new Set(got.map((p) => p.from)).size).toLocaleString()} tone="purple" /></div>
        {note && <p className="mt-3 text-[11px] text-[#9eb2c9]">{note}</p>}
        <div className="mt-4"><button onClick={() => go('transactions', tx as SelectedTransaction | null, account)} className="rounded-xl border border-[#c9d9ea] px-3 py-2 text-xs font-bold text-[#0877ff]">View transactions</button></div></Panel>
    </div>
    <Panel title={`Latest payments of ${account || '…'}`} className="mt-4"><div className="overflow-x-auto"><table className="w-full min-w-[720px] text-left text-xs"><thead className="bg-[#f4f8fc] text-[#607590]"><tr>{['From', 'To', 'Amount', 'Format', 'Time'].map((h) => <th key={h} className="px-3 py-2">{h}</th>)}</tr></thead><tbody>{payments.slice(0, 25).map((p, i) => <tr key={i} className="border-b border-[#dce7f2]"><td className="px-3 py-2 font-mono">{p.from}</td><td className="px-3 py-2 font-mono">{p.to}</td><td className="px-3 py-2">{money(p)}</td><td className="px-3 py-2">{p.format || '—'}</td><td className="px-3 py-2">{when(p.time) || '—'}</td></tr>)}</tbody></table></div></Panel>
  </PageShell>;
}
