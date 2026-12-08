import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import PageShell, { Panel } from '../components/PageShell';
import CaseNetwork from '../components/CaseNetwork';
import { saveContext } from '../state';
import { askV3, clearChatV3, decideV3, getV3Account, getV3Queue, getV3StatusFull, getV3WorkCase, runV3, type V3Account, type V3Check, type V3Claim, type V3Decision, type V3Net, type V3QueueRow, type V3Report, type V3Source, type V3Turn, type V3WorkCase } from '../data/v3';

// One alert, worked end to end: queue -> case -> decision -> outcomes.
// The URL holds the place (#/cases/<case>/<tab>/<account>), and questions, answers and decisions are saved
// on the server per case, so leaving the page and coming back loses nothing.

const VERDICT: Record<string, { text: string; style: string }> = {
  SUPPORTED: { text: 'Likely laundering', style: 'bg-[#fff0f2] text-[#c81e3a] border-[#f7b7c2]' },
  NOT_SUPPORTED: { text: 'Lower priority', style: 'bg-[#eef3f9] text-[#48658a] border-[#d5e1ee]' },
  INSUFFICIENT_EVIDENCE: { text: 'Needs more info', style: 'bg-[#fff7e3] text-[#b45309] border-[#f4d39a]' },
};
const ACTIONS: { id: V3Decision['action']; label: string; style: string }[] = [
  { id: 'escalate', label: 'Escalate / SAR', style: 'border border-[#f3c0c9] bg-white text-[#c81e3a] hover:bg-[#fff0f2]' },
  { id: 'request_kyc', label: 'Request KYC', style: 'border border-[#c9d9ea] bg-white text-[#10233d] hover:bg-[#eef3f9]' },
  { id: 'monitor', label: 'Monitor 7 days', style: 'border border-[#c9d9ea] bg-white text-[#10233d] hover:bg-[#eef3f9]' },
  { id: 'close', label: 'Close', style: 'border border-[#c9d9ea] bg-white text-[#10233d] hover:bg-[#eef3f9]' },
];
const ACTION_TEXT: Record<string, string> = { escalate: 'Escalated', request_kyc: 'KYC requested', monitor: 'Monitoring', close: 'Closed' };
const DEFAULT_SUGGESTED = ['Why was this alert raised?', 'What changed from normal?', 'Which account should I inspect first?', 'What evidence supports or contradicts it?', 'What should I do next?'];

function suggestedQuestions(c: V3WorkCase): string[] {
  const alert = c.case.alert as Record<string, unknown>;
  const sender = String(alert.from_account ?? alert.src_acct ?? c.view.accounts[0]?.account ?? 'the sender');
  const questions = [
    `Why did the detector flag ${sender}'s payment?`,
    `What changed from ${sender}'s normal activity?`,
    `How many past transactions were there between ${sender} and ${String(alert.to_account ?? 'the receiver')}?`,
    c.view.accounts.length > 2 ? 'Which connected account should I inspect first, and why?' : 'What do we know about the sender and receiver?',
    c.view.summary.unusual.some((row) => /counterpart|recipient|account/i.test(row.check)) ? 'Which accounts did the sender pay before this alert?' : 'What evidence supports or contradicts this alert?',
    c.view.summary.normal.length ? 'What looks normal, and does it reduce the concern?' : 'What information is still missing before deciding?',
    'What should I do next to investigate or close this case?',
  ];
  return [...new Set(questions)].filter(Boolean).slice(0, 7);
}
type Tab = 'overview' | 'checks' | 'accounts' | 'network' | 'ask' | 'report';
const TABS: { id: Tab; label: string }[] = [{ id: 'overview', label: 'Overview' }, { id: 'checks', label: 'Normal vs now' }, { id: 'accounts', label: 'Accounts' }, { id: 'network', label: 'Network' }, { id: 'ask', label: 'Ask' }, { id: 'report', label: 'Full report' }];
const DOT: Record<string, string> = { SUPPORTED: 'bg-[#c81e3a]', INSUFFICIENT_EVIDENCE: 'bg-[#f59e0b]', NOT_SUPPORTED: 'bg-[#9eb2c9]' };
const ROUTE_KEY = 'aml:cases-route-3', PREFS_KEY = 'aml:cases-prefs-3';
const ACCOUNT_RE = /\b([0-9A-F]{9})\b/;
const TOKEN_RE = /(\[(?:ev_[a-z0-9_]+|report|history)\]|\b[0-9A-F]{9}\b)/g;

const store = { get: (k: string) => { try { return localStorage.getItem(k) || ''; } catch { return ''; } }, set: (k: string, v: string) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };
const parseRoute = (h: string) => { const [, rawCase = '', t = '', rawAccount = ''] = h.replace(/^#\//, '').split('/'); let c = rawCase, a = rawAccount; try { c = decodeURIComponent(rawCase); a = decodeURIComponent(rawAccount); } catch { /* keep the raw route if a legacy link is malformed */ } return { c, t: (TABS.some((x) => x.id === t) ? t : 'overview') as Tab, a }; };

// clicking an account or an evidence id anywhere in the case goes through here
const Ctx = createContext<{ focus: string; setFocus: (id: string) => void; openAccount: (id: string) => void; caseAccounts: Set<string> }>({ focus: '', setFocus: () => undefined, openAccount: () => undefined, caseAccounts: new Set() });

function Verdict({ v, small = false }: { v?: string; small?: boolean }) {
  const s = VERDICT[v ?? ''] ?? { text: v ?? '—', style: 'bg-[#eef3f9] text-[#607590] border-[#dce7f2]' };
  return <span className={`inline-flex whitespace-nowrap rounded-full border font-bold ${small ? 'px-2 py-0.5 text-[10px]' : 'px-3 py-1 text-xs'} ${s.style}`}>{s.text}</span>;
}

function Chip({ id }: { id: string }) {
  const { focus, setFocus, openAccount, caseAccounts } = useContext(Ctx);
  if (id === 'history') return <button onClick={() => openAccount([...caseAccounts][0])} className="mx-0.5 rounded-md bg-[#f2eafe] px-1.5 py-0.5 font-mono text-[10px] text-[#7c3aed]">account history</button>;
  return <button onClick={() => setFocus(focus === id ? '' : id)} className={`mx-0.5 rounded-md px-1.5 py-0.5 font-mono text-[10px] ${focus === id ? 'bg-[#0877ff] text-white' : 'bg-[#eaf3ff] text-[#0877ff] hover:bg-[#d6e8ff]'}`}>{id}</button>;
}

function Acct({ id }: { id: string }) {
  const { openAccount } = useContext(Ctx);
  return <button onClick={() => openAccount(id)} className="font-mono font-semibold text-[#0877ff] underline decoration-[#bcd6f5] underline-offset-2 hover:decoration-[#0877ff]">{id}</button>;
}

// text with clickable account ids and [ev_x] citations
function Rich({ text }: { text: string }) {
  return <>{text.split(TOKEN_RE).map((p, i) => { const ev = p.match(/^\[(ev_[a-z0-9_]+|report|history)\]$/); return ev ? <Chip key={i} id={ev[1]} /> : ACCOUNT_RE.test(p) && p.length === 9 ? <Acct key={i} id={p} /> : <span key={i}>{p}</span>; })}</>;
}

function Box({ title, children, className = '' }: { title: ReactNode; children: ReactNode; className?: string }) {
  return <div className={`min-w-0 rounded-xl border border-[#e3ebf4] bg-white p-4 ${className}`}><p className="mb-2 text-xs font-bold text-[#607590]">{title}</p>{children}</div>;
}

function Network({ net }: { net: V3Net }) {
  const { focus, setFocus, openAccount } = useContext(Ctx);
  return <CaseNetwork net={net} focus={focus} onFocus={setFocus} onAccount={openAccount} />;
}

function Checks({ rows }: { rows: V3Check[] }) {
  const { focus, setFocus } = useContext(Ctx);
  const dot = { unusual: 'bg-[#c81e3a]', normal: 'bg-[#10b981]', info: 'bg-[#c3d3e4]' };
  return <table className="w-full text-left text-[13px]"><thead className="text-[10px] uppercase text-[#607590]"><tr><th className="w-[30%] py-1.5 pr-2">Check</th><th className="pr-2">This payment</th><th className="w-[30%]">Context</th></tr></thead>
    <tbody>{rows.map((r, i) => <tr key={i} onClick={() => setFocus(focus === r.evidence_id ? '' : r.evidence_id)} className={`cursor-pointer border-t border-[#eef3f9] align-top ${focus === r.evidence_id ? 'bg-[#eaf3ff]' : 'hover:bg-[#f5f9fd]'}`}>
      <td className="py-2 pr-2"><span className={`mr-2 inline-block size-2 rounded-full ${dot[r.status]}`} />{r.check}</td>
      <td className={`pr-2 ${r.status === 'unusual' ? 'font-semibold text-[#c81e3a]' : 'text-[#10233d]'}`}><Rich text={r.now} /></td>
      <td className="text-[#607590]"><Rich text={r.usual} /></td></tr>)}</tbody></table>;
}

function Claims({ claims }: { claims: V3Claim[] }) {
  const { focus } = useContext(Ctx);
  return claims.length ? <ul className="space-y-1.5">{claims.map((c, i) => <li key={i} className={`rounded-lg px-2 py-1 text-sm leading-5 text-[#304a6b] ${c.evidence_ids.includes(focus) ? 'bg-[#eaf3ff]' : ''}`}><Rich text={c.claim} /> {c.evidence_ids.map((id) => <Chip key={id} id={id} />)}</li>)}</ul>
    : <p className="text-sm text-[#9eb2c9]">None</p>;
}

function AccountView({ caseId, id, onAsk }: { caseId: string; id: string; onAsk: (q: string) => void }) {
  const [a, setA] = useState<V3Account | null>(null);
  const [err, setErr] = useState('');
  useEffect(() => { setA(null); setErr(''); getV3Account(caseId, id).then(setA).catch((e) => setErr(String(e.message || e))); }, [caseId, id]);
  if (err) return <p className="rounded-lg bg-[#fff7e3] p-3 text-sm text-[#b45309]">{err}</p>;
  if (!a) return <p className="text-sm text-[#607590]">Loading {id}…</p>;
  if (!a.found) return <p className="text-sm text-[#607590]">{a.note || `No transactions for ${id} before this alert.`}</p>;
  const side = (title: string, s?: V3Account['sent']) => <Box title={title}>{!s?.total ? <p className="text-sm text-[#9eb2c9]">None</p> : <dl className="grid grid-cols-2 gap-x-3 gap-y-1 text-sm">
    <dt className="text-[#607590]">Payments</dt><dd>{s.total}{s.last_7d != null ? ` · ${s.last_7d} in 7 d · ${s.last_24h} in 24 h` : ' listed in this case'}</dd>
    <dt className="text-[#607590]">Counterparties</dt><dd>{s.counterparties}{s.counterparties_7d != null ? ` · ${s.counterparties_7d} in 7 d` : ''}</dd>
    {s.median_amount != null && <><dt className="text-[#607590]">Median</dt><dd>{s.median_amount.toLocaleString()} {s.main_currency}</dd>
    <dt className="text-[#607590]">Largest</dt><dd>{s.largest_amount?.toLocaleString()} {s.main_currency}</dd></>}
    <dt className="text-[#607590]">Formats</dt><dd>{Object.entries(s.formats ?? {}).map(([k, v]) => `${k} ${v}`).join(', ')}</dd></dl>}</Box>;
  return <div className="space-y-4">
    <div className="flex flex-wrap items-start justify-between gap-3"><div><h3 className="font-mono text-lg font-extrabold">{a.account}</h3>
      <p className="text-sm text-[#607590]">{a.role_in_case} · {a.first_seen ? `first seen ${a.first_seen.replace('T', ' ').slice(0, 16)} · ` : ''}{a.transactions_before_alert} transactions before the alert</p></div>
      <button onClick={() => onAsk(`Tell me about account ${a.account}: what is its role in this case and is its activity normal?`)} className="rounded-lg border border-[#c9d9ea] px-3 py-1.5 text-xs font-bold text-[#0877ff]">Ask about this account</button></div>
    {a.linked_case_accounts?.length ? <p className="text-sm"><span className="text-[#607590]">Also deals with accounts in this case: </span>{a.linked_case_accounts.filter((x) => x !== a.account).map((x) => <span key={x} className="mr-2"><Acct id={x} /></span>)}</p> : null}
    <div className="grid gap-4 md:grid-cols-2">{side('Sent', a.sent)}{side('Received', a.received)}</div>
    <Box title={`Latest ${a.recent?.length ?? 0} transactions before the alert`}><div className="max-h-[340px] overflow-auto"><table className="w-full text-left text-xs"><thead className="sticky top-0 bg-white text-[10px] uppercase text-[#607590]"><tr><th className="py-1">Time</th><th>Direction</th><th>Counterparty</th><th className="text-right">Amount</th><th className="pl-3">Format</th></tr></thead>
      <tbody>{a.recent?.map((t, i) => <tr key={i} className={`border-t border-[#f2f6fb] ${t.in_case ? 'bg-[#f8fbff]' : ''}`}><td className="whitespace-nowrap py-1 pr-2">{t.time.replace('T', ' ').slice(5, 16)}</td><td className={t.direction === 'sent' ? 'text-[#c81e3a]' : 'text-[#059669]'}>{t.direction}</td>
        <td className="pr-2"><Acct id={t.counterparty} />{t.in_case && <span className="ml-1 text-[10px] text-[#607590]">({t.in_case})</span>}</td><td className="whitespace-nowrap text-right">{t.amount.toLocaleString()} {t.currency}</td><td className="pl-3 text-[#607590]">{t.format}</td></tr>)}</tbody></table></div></Box>
    <p className="text-[11px] text-[#9eb2c9]">{a.note}</p>
  </div>;
}

// what the answer checker found wrong with a model answer
const warn = (m?: V3Turn['meta']) => !m ? [] : [
  ...(m.checks.invalid_citations.length ? [`unknown evidence ${m.checks.invalid_citations.join(', ')}`] : []),
  ...(m.checks.unknown_accounts?.length ? [`accounts not in the case ${m.checks.unknown_accounts.join(', ')}`] : []),
  ...(m.checks.ungrounded_numbers.length ? [`numbers not in the case ${m.checks.ungrounded_numbers.join(', ')}`] : []),
  ...(m.checks.uncited ? ['no evidence cited'] : [])];

// What stands out on a live case: picked and written by Llama during the live run. If that call failed, the code's own list is shown and says so.
function LiveStandsOut({ c, busy, onRun }: { c: V3WorkCase; busy: boolean; onRun: () => void }) {
  const entry = c.reports[c.primary], out = entry.stands_out, points = out?.points;
  return <Box title={<span className="flex items-center justify-between gap-2"><span>What stands out, most extreme first · {(points ?? c.view.summary.unusual).length} of {out?.checks_read ?? c.view.summary.checks} checks</span>
    <button onClick={onRun} disabled={busy} className="rounded-lg border border-[#c9d9ea] px-2 py-1 text-[#0877ff] disabled:opacity-40">{busy ? 'Investigating…' : 'Run again'}</button></span>}>
    <Points rows={points ?? c.view.summary.unusual} />
    <p className="mt-3 text-[10px] text-[#607590]">{points
      ? <>Picked and written by Llama from the Normal vs now checks · {((entry.latency_s ?? 0) + (out?.latency_s ?? 0)).toFixed(1)} s in all · {out?.problems?.length ? <span className="font-bold text-[#b45309]">check: {out.problems.join(' · ')}</span> : 'numbers and accounts match the checks'}</>
      : <span className="font-bold text-[#b45309]">{out?.error ? `Llama could not write this list (${out.error}). ` : 'This report was run before Llama wrote this list. '}Shown: the code checks. Use Run again.</span>}</p>
  </Box>;
}

function Points({ rows }: { rows: V3Check[] }) {
  return rows.length ? <ul className="space-y-2">{rows.map((u) => <li key={u.check} className="text-sm"><span className="font-bold text-[#10233d]">{u.check}</span> <Chip id={u.evidence_id} /><br /><span className="text-[#c81e3a]"><Rich text={u.now} /></span>{u.usual && <span className="text-[#607590]"> · <Rich text={u.usual} /></span>}</li>)}</ul>
    : <p className="text-sm text-[#607590]">Nothing unusual against this account's own history.</p>;
}

function Ask({ caseId, initial, mode, draft, setDraft, suggested }: { caseId: string; initial: V3Turn[]; mode?: 'modal' | 'local'; draft: string; setDraft: (q: string) => void; suggested: string[] }) {
  const [turns, setTurns] = useState<V3Turn[]>(initial);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const end = useRef<HTMLDivElement>(null);
  const questions = suggested.length ? suggested : DEFAULT_SUGGESTED;
  useEffect(() => { setTurns(initial); setErr(''); }, [caseId, initial]);
  useEffect(() => { end.current?.scrollIntoView({ block: 'nearest' }); }, [turns, busy]);
  const send = async (question: string) => {
    if (!question.trim() || busy) return;
    setTurns((t) => [...t, { role: 'user', content: question }]); setDraft(''); setBusy(true); setErr('');
    try { const a = await askV3(caseId, question); setTurns((t) => [...t, { role: 'assistant', content: a.answer, meta: a }]); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); setTurns((t) => t.slice(0, -1)); setDraft(question); }
    finally { setBusy(false); }
  };
  const clear = async () => {
    setErr('');
    try { await clearChatV3(caseId); setTurns([]); }
    catch (e) { setErr(e instanceof Error ? e.message : String(e)); }
  };
  return <div className="flex min-h-[540px] flex-col">
    <div className="sticky top-0 z-10 -mx-5 border-b border-[#eef3f9] bg-white/95 px-5 pb-3 backdrop-blur">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div><p className="text-sm font-extrabold text-[#10233d]">Ask the case assistant</p><p className="mt-0.5 text-xs text-[#607590]">Click a question or write your own. Answers use this case only and show their evidence checks.</p></div>
        <span className="rounded-full bg-[#e9fbf4] px-2 py-1 text-[10px] font-bold text-[#059669]">{mode === 'modal' ? 'Modal chat connected' : 'Local grounded chat'}</span>
      </div>
      <div className="mt-3 flex gap-2 overflow-x-auto pb-1" aria-label="Recommended questions">
        {questions.map((question) => <button key={question} type="button" disabled={busy} onClick={() => void send(question)} className="min-w-fit rounded-full border border-[#c9d9ea] bg-[#f8fbff] px-3 py-1.5 text-xs font-semibold text-[#0877ff] transition hover:border-[#0877ff] hover:bg-[#eaf3ff] disabled:cursor-not-allowed disabled:opacity-40">{question}</button>)}
      </div>
    </div>
    {mode !== 'modal' && <p className="mt-3 rounded-lg bg-[#f5f9fd] p-2 text-xs text-[#607590]">Modal is offline, so answers use the grounded local case assistant. Start the optional Modal endpoint to use the remote model.</p>}
    <div className="min-h-[280px] flex-1 space-y-3 overflow-y-auto py-4">
      {turns.length === 0 && <div className="rounded-xl border border-dashed border-[#c9d9ea] bg-[#f8fbff] px-4 py-8 text-center"><p className="text-sm font-semibold text-[#304a6b]">Start with one of the recommended questions above.</p><p className="mt-1 text-xs text-[#607590]">The assistant will explain the alert in plain language and link its claims back to the case evidence.</p></div>}
      {turns.map((t, i) => t.role === 'user'
        ? <div key={i} className="ml-auto w-fit max-w-[80%] rounded-2xl rounded-br-sm bg-[#10233d] px-3 py-2 text-sm text-white">{t.content}</div>
        : <div key={i} className="max-w-[92%]"><div className="mb-1 flex items-center gap-1.5 text-[10px] font-bold text-[#607590]"><span className="grid size-5 place-items-center rounded-full bg-[#eaf3ff] text-[9px] text-[#0877ff]">AI</span>Case assistant</div><div className="whitespace-pre-wrap rounded-2xl rounded-bl-sm border border-[#dce7f2] bg-[#f8fbff] px-3 py-2 text-sm leading-6 text-[#10233d]"><Rich text={t.content} /></div>
          <p className="mt-1 pl-1 text-[10px] text-[#9eb2c9]">{t.at ? `${t.at.replace('T', ' ').slice(5, 16)} · ` : ''}{t.meta?.mode ? (t.meta.mode === 'modal' ? (t.meta.by_code ? 'listed from the case evidence, no model · ' : t.meta.replaced ? `Llama 3.1 8B, ${t.meta.replaced} sentence${t.meta.replaced === 1 ? '' : 's'} replaced by the evidence wording · ` : t.meta.free_question ? 'Llama 3.1 8B, free question: check the evidence · ' : 'Llama 3.1 8B from code-picked facts · ') : <span className="font-bold text-[#b45309]">{t.meta.mode === 'local-fallback' ? 'model unreachable, local template' : 'local template, no model'} · </span>) : ''}{t.meta ? `${t.meta.latency_s.toFixed(1)} s · ` : ''}{warn(t.meta).length ? <span className="font-bold text-[#b45309]">check: {warn(t.meta).join(' · ')}</span> : 'citations and numbers verified'}</p>
          {t.meta?.calls?.length ? <details className="mt-1 pl-1 text-[10px] text-[#607590]"><summary className="cursor-pointer font-bold text-[#0877ff]">{t.meta.calls.length} live LLM call{t.meta.calls.length === 1 ? '' : 's'} on Modal</summary>
            <ul className="mt-1 space-y-0.5 font-mono">{t.meta.calls.map((x) => <li key={x.id}>{new Date(x.at).toLocaleString('en-US', { timeZone: 'America/Los_Angeles', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit', timeZoneName: 'short' })} · {x.prompt_tokens} tokens read · {x.output_tokens} written · {x.seconds.toFixed(2)} s · {x.id}</li>)}</ul></details> : null}</div>)}
      {busy && <p className="text-xs text-[#607590]">Reading the case… (a cold GPU may take a few minutes to wake)</p>}
      <div ref={end} />
    </div>
    {err && <p className="mt-2 rounded-lg bg-[#fff7e3] p-2 text-xs text-[#b45309]">{err}</p>}
    <form className="sticky bottom-0 mt-auto flex gap-2 border-t border-[#eef3f9] bg-white/95 pt-3 backdrop-blur" onSubmit={(e) => { e.preventDefault(); void send(draft); }}>
      <input value={draft} onChange={(e) => setDraft(e.target.value)} disabled={busy} aria-label="Ask a question about this case" placeholder="Ask about this alert…" className="h-10 min-w-0 flex-1 rounded-xl border border-[#c9d9ea] bg-white px-3 text-sm" />
      <button disabled={busy || !draft.trim()} className="rounded-xl bg-[#0877ff] px-4 text-sm font-bold text-white disabled:opacity-40">{busy ? 'Reading…' : 'Ask'}</button>
      {turns.length > 0 && <button type="button" onClick={() => void clear()} className="px-1 text-xs text-[#9eb2c9] hover:text-[#607590]">Clear</button>}</form>
  </div>;
}

function Outcomes({ queue }: { queue: V3QueueRow[] }) {
  const decided = queue.filter((r) => r.decision);
  const piles = [{ name: 'Likely laundering', n: 297, l: 280, ok: 17 }, { name: 'Lower priority or needs more info', n: 203, l: 109, ok: 94 }];
  return <div className="grid gap-4 xl:grid-cols-2">
    <Panel title="How the investigator sorts the queue (frozen test, 500 alerts)">
      <p className="-mt-2 mb-4 text-sm text-[#607590]">Before the investigator, 78% of alerts are laundering. Its first pile is 94% laundering; the second still holds 109 laundering cases, so it is reviewed later, never auto-closed.</p>
      {piles.map((p) => <div key={p.name} className="mb-4"><div className="mb-1 flex justify-between text-sm font-bold"><span>{p.name}</span><span>{p.n} alerts</span></div>
        <div className="flex h-8 gap-0.5 overflow-hidden rounded-md text-xs font-bold text-white"><span className="flex items-center bg-[#c81e3a] px-2" style={{ width: `${(p.l / p.n) * 100}%` }}>{p.l} laundering</span><span className="flex items-center bg-[#10b981] px-2" style={{ width: `${(p.ok / p.n) * 100}%` }}>{p.ok > 30 ? `${p.ok} legitimate` : p.ok}</span></div></div>)}
      <p className="text-xs text-[#607590]">Source: results/final_v3.json (tag final-test-v1). Balanced accuracy: investigator 0.747, rules 0.689, score only 0.661.</p>
    </Panel>
    <Panel title="Why each model is in the flow">
      <table className="w-full text-left text-[13px]"><tbody className="align-top">
        {[['M4 XGBoost', 'Scores every transaction cheaply and raises the alert'], ['Llama dropout', 'Reads the evidence, writes the cited report, sorts the queue'], ['Base Llama', 'Answers the analyst’s questions from the case only'], ['Code checks', 'Normal vs now, source of funds, round trips, account history'], ['Rules', 'Fallback when a report fails verification; baseline to beat'], ['Score only', 'Shows the LLM is not copying the detector score'], ['Gemma', 'Larger model tried; lower accuracy and 3× slower']].map(([m, j]) => <tr key={m} className="border-t border-[#eef3f9]"><td className="w-[30%] py-2 pr-2 font-bold">{m}</td><td className="text-[#607590]">{j}</td></tr>)}</tbody></table>
      <p className="mt-4 text-sm font-bold">Decisions so far: {decided.length}</p>
      <p className="text-xs text-[#607590]">{ACTIONS.map((a) => `${ACTION_TEXT[a.id]} ${decided.filter((r) => r.decision === a.id).length}`).join(' · ')}</p>
    </Panel>
  </div>;
}

export default function CaseWorkflowPage() {
  const start = useMemo(() => { const h = parseRoute(window.location.hash); const r = h.c ? h : parseRoute(store.get(ROUTE_KEY) || '#/cases'); return r.c.startsWith('test_') ? { ...r, c: `live_${r.c}` } : r; }, []);
  const prefs = useMemo(() => { try { return JSON.parse(store.get(PREFS_KEY) || '{}') as { filter?: 'open' | 'decided' | 'all'; truth?: boolean }; } catch { return {}; } }, []);
  const source: V3Source = start.c.startsWith('val_') ? 'dev' : 'live'; // one queue on the page; a dev case still opens by its own link
  const [view, setView] = useState<'work' | 'outcomes'>('work');
  const [tab, setTab] = useState<Tab>(start.t);
  const [account, setAccount] = useState(start.a);
  const [queue, setQueue] = useState<V3QueueRow[]>([]);
  const [filter, setFilter] = useState<'open' | 'decided' | 'all'>(prefs.filter ?? 'open');
  const [search, setSearch] = useState('');
  const [selected, setSelected] = useState(start.c);
  const [c, setC] = useState<V3WorkCase | null>(null);
  const [focus, setFocus] = useState('');
  const [status, setStatus] = useState<{ llm_enabled: boolean; chat_enabled: boolean; chat_mode?: 'modal' | 'local' }>({ llm_enabled: false, chat_enabled: true, chat_mode: 'local' });
  const [showTruth, setShowTruth] = useState(Boolean(prefs.truth));
  const [pending, setPending] = useState<V3Decision['action'] | null>(null);
  const [note, setNote] = useState('');
  const [draft, setDraft] = useState('');
  const [live, setLive] = useState<{ report: V3Report; latency_s: number } | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [navigatorOpen, setNavigatorOpen] = useState(false);
  const [demoRunning, setDemoRunning] = useState(false);
  const [demoCount, setDemoCount] = useState(0);
  const listRef = useRef<HTMLUListElement>(null);
  const selectedRef = useRef(selected);
  selectedRef.current = selected;

  useEffect(() => { getV3StatusFull().then(setStatus).catch(() => undefined); }, []);
  useEffect(() => { store.set(PREFS_KEY, JSON.stringify({ filter, truth: showTruth })); }, [source, filter, showTruth]);
  useEffect(() => {
    let active = true;
    setQueue([]);
    setFilter('open');
    setDemoRunning(false);
    setDemoCount(0);
    setNavigatorOpen(false);
    setError('');
    getV3Queue(source).then((r) => {
      if (!active) return;
      const items = Array.isArray(r.items) ? r.items : [];
      setQueue(items);
      setSelected((cur) => items.some((x) => x.case_id === cur) || cur.startsWith('live_') ? cur : (items.find((x) => !x.decision) ?? items[0])?.case_id ?? '');
    }).catch((e) => {
      if (!active) return;
      setQueue([]);
      setSelected('');
      setC(null);
      setError(`Unable to load the queue. ${String(e.message || e)}`);
    });
    return () => { active = false; };
  }, [source]);
  useEffect(() => {
    let active = true;
    const fallback = queue.find((x) => !x.decision) ?? queue[0];
    if (queue.length && (!selected || (!queue.some((x) => x.case_id === selected) && !selected.startsWith('live_')))) { // a live_ alert from Overview may be outside the queue
      setC(null);
      if (fallback && fallback.case_id !== selected) setSelected(fallback.case_id);
      return () => { active = false; };
    }
    if (!selected) {
      setC(null);
      return () => { active = false; };
    }
    if (c?.case_id === selected) return () => { active = false; }; // only the queue row changed
    setC(null); setFocus(''); setNote(''); setPending(null); setLive(null); setError('');
    getV3WorkCase(selected).then((next) => {
      if (!active) return;
      setC(next);
      setError('');
    }).catch((e) => {
      if (!active) return;
      // A stale URL/local-storage id should recover to the first valid queue item
      // instead of leaving the workspace stuck on a raw not_found response.
      if (/not_found|not found/i.test(String(e.message || e)) && fallback && fallback.case_id !== selected) {
        setSelected(fallback.case_id);
        return;
      }
      setError(`Unable to load this case. ${String(e.message || e)}`);
    });
    return () => { active = false; };
  }, [selected, queue]);
  useEffect(() => { if (c) saveContext({ case_id: c.case_id, Timestamp: String(c.case.alert.time), src_acct: String(c.case.alert.from_account), dst_acct: String(c.case.alert.to_account),
    'Amount Paid': c.case.alert.amount_paid, 'Payment Currency': c.case.alert.payment_currency, 'Payment Format': c.case.alert.payment_format, xgboost_score: c.case.detector.score }, String(c.case.alert.from_account), c.case_id); }, [c?.case_id]);
  const demoSequence = useMemo(() => [...queue].sort((a, b) => a.as_of.localeCompare(b.as_of)), [queue]);
  const demoComplete = demoCount > 0 && demoCount >= demoSequence.length;
  useEffect(() => {
    if (!demoRunning || source !== 'dev' || demoCount >= demoSequence.length) {
      if (demoRunning && demoCount >= demoSequence.length) setDemoRunning(false);
      return undefined;
    }
    const timer = window.setTimeout(() => setDemoCount((count) => Math.min(count + 8, demoSequence.length)), 500);
    return () => window.clearTimeout(timer);
  }, [demoRunning, source, demoCount, demoSequence.length]);
  useEffect(() => { // keep the place in the URL and in local storage
    if (!selected) return;
    const route = `#/cases/${selected}/${tab}${tab === 'accounts' && account ? `/${account}` : ''}`;
    window.history.replaceState(null, '', route); store.set(ROUTE_KEY, route);
  }, [selected, tab, account]);
  useEffect(() => { listRef.current?.querySelector('[data-selected="true"]')?.scrollIntoView({ block: 'nearest' }); }, [selected, queue.length, demoCount]);

  const displayQueue = demoRunning && source === 'dev' ? demoSequence.slice(0, demoCount) : queue;
  const shown = useMemo(() => displayQueue.map((r, i) => ({ r, i })).filter(({ r }) => (filter === 'all' || (filter === 'open' ? !r.decision : Boolean(r.decision)))
    && (!search || `${r.from} ${r.to} ${r.case_id}`.toLowerCase().includes(search.toLowerCase()))), [displayQueue, filter, search]);
  const report: V3Report | undefined = live?.report ?? (c ? c.reports[c.primary]?.report : undefined);
  const verdict = report?.verification?.final_verdict ?? report?.assessment.verdict;
  const awaitingLlm = c != null && c.source !== 'dev' && c.primary === 'rules';
  const notRun = (r: V3QueueRow) => source !== 'dev' && r.verdict_by === 'rules';
  const rank = displayQueue.findIndex((r) => r.case_id === selected);
  const evidence = c?.case.evidence.find((e) => e.id === focus);
  const caseAccounts = useMemo(() => new Set(c?.view.accounts.map((a) => a.account) ?? []), [c]);
  const sender = String(c?.case.alert.from_account ?? '');
  const openAccount = (id: string) => { setAccount(id || sender); setTab('accounts'); };
  const askAbout = (q: string) => { setDraft(q); setTab('ask'); };
  const startCaseDemo = () => {
    if (source !== 'dev' || !demoSequence.length) return;
    setError('');
    setFilter('all');
    setDemoCount(Math.min(8, demoSequence.length));
    setDemoRunning(true);
    setSelected(demoSequence[0].case_id);
    setTab('overview');
    setNavigatorOpen(false);
  };

  const decide = async () => {
    if (!c || !pending) return; setBusy('decide');
    try { const d = await decideV3(c.case_id, pending, note); setC({ ...c, decision: d }); setPending(null); setQueue((q) => q.map((r) => r.case_id === c.case_id ? { ...r, decision: pending } : r)); }
    catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(''); }
  };
  const nextCase = () => { const next = queue.slice(rank + 1).find((r) => !r.decision) ?? queue.find((r) => !r.decision && r.case_id !== selected); if (next) { setSelected(next.case_id); setTab('overview'); } };
  // Replay alerts: the server keeps the report and rebuilds the whole case view from it, so the page then reads like a
  // dev case. Dev cases keep their evaluated report; a re-run there is only shown until the case is left.
  const runLive = async () => {
    if (!c) return;
    const id = c.case_id, replay = c.source !== 'dev';
    setBusy('llm'); setError('');
    try {
      const result = await runV3(id, 'llm');
      const next = replay ? await getV3WorkCase(id) : null;
      if (next) {
        const r = result.report, v = r.verification?.final_verdict ?? r.assessment.verdict;
        setQueue((q) => q.map((x) => x.case_id === id ? { ...x, verdict: v, risk: r.assessment.risk_level, pattern: v === 'SUPPORTED' ? r.assessment.pattern : null, verdict_by: 'llama-live' } : x));
      }
      if (selectedRef.current !== id) return; // the analyst moved on; the saved report is there when they return
      if (next) { setC(next); setTab('overview'); } else setLive(result);
    } catch (e) { setError(`Live report for ${id} failed. ${e instanceof Error ? e.message : String(e)}`); } finally { setBusy(''); }
  };

  return <PageShell title="Case workflow" subtitle="Pick an alert, review it, decide. Every finding links to its evidence."
    action={<div className="flex flex-wrap items-center justify-end gap-2">
      {view === 'work' && <button onClick={() => setNavigatorOpen(true)} className="rounded-xl border border-[#c9d9ea] bg-white px-3 py-2 text-sm font-bold text-[#48658a] hover:border-[#0877ff] hover:text-[#0877ff]">Browse cases <span className="ml-1 rounded-full bg-[#eaf3ff] px-1.5 py-0.5 text-xs text-[#0877ff]">{queue.length}</span></button>}
      <div className="flex rounded-xl border border-[#c9d9ea] bg-white p-1">{(['work', 'outcomes'] as const).map((t) => <button key={t} onClick={() => setView(t)} className={`rounded-lg px-4 py-1.5 text-sm font-bold ${view === t ? 'bg-[#10233d] text-white' : 'text-[#48658a]'}`}>{t === 'work' ? 'Cases' : 'Outcomes'}</button>)}</div>
    </div>}>
    {error && <p className="mb-3 cursor-pointer rounded-xl bg-[#fff7e3] p-3 text-sm text-[#b45309]" onClick={() => setError('')}>{error} (click to dismiss)</p>}
    {view === 'outcomes' ? <Outcomes queue={queue} /> : <div className="space-y-4">
      {source === 'dev' && <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#dce7f2] bg-white p-4">
        <div><p className="text-sm font-bold text-[#10233d]">Investigation queue</p><p className="mt-0.5 text-xs text-[#607590]">{
          demoRunning ? `Receiving ${demoCount} of ${demoSequence.length} labelled dev cases…`
            : demoComplete ? `Demo complete · all ${demoSequence.length} labelled cases received`
              : '400 labelled dev cases are ready for a live-style demo.'}</p></div>
        <div className="flex flex-wrap items-center gap-3">
          {source === 'dev' && <button onClick={startCaseDemo} disabled={demoRunning || !queue.length} className="rounded-xl bg-[#0877ff] px-3 py-2 text-sm font-bold text-white disabled:cursor-not-allowed disabled:opacity-45">{demoRunning ? `Receiving ${demoCount}/${demoSequence.length}` : demoComplete ? 'Replay 400 cases again' : 'Start 400-case demo'}</button>}
        </div>
      </div>}

      {navigatorOpen && <>
        <button aria-label="Close case navigator" className="fixed inset-0 z-40 cursor-default bg-[#10233d]/20" onClick={() => setNavigatorOpen(false)} />
        <aside role="dialog" aria-modal="true" aria-label="Case navigator" className="fixed inset-y-0 right-0 z-50 flex w-[min(390px,94vw)] min-w-0 flex-col border-l border-[#dce7f2] bg-white shadow-2xl">
          <div className="space-y-3 border-b border-[#eef3f9] p-4">
            <div className="flex items-start justify-between gap-3"><div><p className="text-base font-extrabold text-[#10233d]">Case navigator</p><p className="text-xs text-[#607590]">{displayQueue.length} visible · {queue.filter((r) => !r.decision).length} open</p></div><button aria-label="Close case navigator" onClick={() => setNavigatorOpen(false)} className="rounded-lg px-2 py-1 text-xl leading-none text-[#607590] hover:bg-[#f2f6fb]">×</button></div>
            <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search account or case" className="h-9 w-full rounded-lg border border-[#dce7f2] px-3 text-xs" />
            <div className="flex gap-1">{(['open', 'decided', 'all'] as const).map((f) => <button key={f} onClick={() => setFilter(f)} className={`flex-1 rounded-md py-1.5 text-xs font-bold capitalize ${filter === f ? 'bg-[#10233d] text-white' : 'bg-[#f2f6fb] text-[#48658a]'}`}>{f}</button>)}</div>
          </div>
          <ul ref={listRef} className="min-h-0 flex-1 overflow-auto">{shown.map(({ r, i }) => <li key={r.case_id}><button data-selected={selected === r.case_id} onClick={() => { setSelected(r.case_id); setTab('overview'); setNavigatorOpen(false); }} className={`flex w-full items-center gap-2 border-b border-[#f2f6fb] px-4 py-3 text-left ${selected === r.case_id ? 'bg-[#eaf3ff]' : 'hover:bg-[#f8fbff]'}`}>
            <span className={`size-2 shrink-0 rounded-full ${notRun(r) ? 'bg-[#dce7f2]' : DOT[r.verdict] ?? 'bg-[#dce7f2]'}`} title={notRun(r) ? 'Not investigated yet' : VERDICT[r.verdict]?.text} />
            <span className="min-w-0 flex-1"><span className="block truncate font-mono text-[11px] font-bold text-[#10233d]">{r.from} → {r.to}</span><span className="block truncate text-[10px] text-[#607590]">#{i + 1} · {Number(r.amount).toLocaleString()} {r.currency}{r.unusual ? <span className="font-bold text-[#c81e3a]"> · {r.unusual} red checks</span> : null}{notRun(r) ? ' · not run yet' : r.verdict === 'SUPPORTED' ? ` · ${r.risk.toLowerCase()}` : ''}</span></span>
            {r.decision ? <span className="rounded bg-[#10233d] px-1.5 py-0.5 text-[9px] font-bold text-white">{ACTION_TEXT[r.decision]}</span> : showTruth && r.is_laundering != null ? <span className={`text-[9px] font-bold ${r.is_laundering ? 'text-[#c81e3a]' : 'text-[#059669]'}`}>{r.is_laundering ? 'laund.' : 'legit'}</span> : null}
          </button></li>)}{!shown.length && <li className="p-6 text-center text-xs text-[#9eb2c9]">No cases match these filters.</li>}</ul>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-[#eef3f9] px-4 py-3 text-[10px] text-[#607590]"><span><span className="mr-1 inline-block size-2 rounded-full bg-[#c81e3a]" />likely</span><span><span className="mr-1 inline-block size-2 rounded-full bg-[#f59e0b]" />needs info</span><span><span className="mr-1 inline-block size-2 rounded-full bg-[#9eb2c9]" />lower</span>{source === 'dev' && <label className="ml-auto flex items-center gap-1"><input type="checkbox" checked={showTruth} onChange={(e) => setShowTruth(e.target.checked)} />truth</label>}</div>
        </aside>
      </>}

      <Ctx.Provider value={{ focus, setFocus, openAccount, caseAccounts: new Set([sender, ...caseAccounts]) }}>
      <section className="min-w-0">{!c || !report ? <div className="rounded-2xl border border-[#dce7f2] bg-white p-6 text-sm text-[#607590]">{selected ? 'Loading case…' : 'Pick an alert from the queue.'}</div> : <div className="rounded-2xl border border-[#dce7f2] bg-white">
        <header className="border-b border-[#eef3f9] p-5 pb-0">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0"><p className="text-xs text-[#607590]">{rank >= 0 ? `#${rank + 1} in queue` : 'opened from the alert stream'} · {c.case_id}{live || c.primary === 'llama-live' ? ' · live Llama report' : awaitingLlm ? ' · no LLM report yet' : ''}</p>
              <h2 className="mt-0.5 text-xl font-extrabold"><Acct id={sender} /> <span className="text-[#9eb2c9]">→</span> <Acct id={String(c.case.alert.to_account)} /></h2>
              <p className="mt-0.5 text-sm text-[#304a6b]">{Number(c.case.alert.amount_paid).toLocaleString()} {String(c.case.alert.payment_currency)} · {String(c.case.alert.payment_format)} · {String(c.case.alert.time).replace('T', ' ').slice(0, 16)}</p></div>
            <div className="flex flex-col items-end gap-1">{awaitingLlm ? <span className="rounded-full border border-[#dce7f2] bg-[#f5f9fd] px-3 py-1 text-xs font-bold text-[#607590]">Not investigated yet</span> : <Verdict v={verdict} />}
              <span className="text-xs text-[#607590]">{verdict === 'SUPPORTED' && !awaitingLlm ? `risk ${report.assessment.risk_level.toLowerCase()} · pattern guess: ${report.assessment.pattern.replace(/_/g, ' ').toLowerCase()} · ` : ''}score {Number(c.case.detector.score).toFixed(3)}</span>
              {showTruth && c.label && <span className={`text-[10px] font-bold ${c.label.is_laundering ? 'text-[#c81e3a]' : 'text-[#059669]'}`}>truth: {c.label.is_laundering ? `laundering${c.label.pattern ? `, ${c.label.pattern.replace(/_/g, ' ').toLowerCase()}` : ''}` : 'legitimate'}</span>}</div>
          </div>
          {!awaitingLlm && <p className="mt-3 rounded-lg border-l-4 border-[#c81e3a] bg-[#fdf6f7] px-3 py-2 text-sm leading-6 text-[#10233d]"><Rich text={c.view.summary.story} /></p>}
          {awaitingLlm && <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#b9d7ff] bg-[#eaf3ff] p-3">
            <p className="min-w-0 flex-1 text-sm text-[#304a6b]">{busy === 'llm' ? 'Llama is reading the case evidence. This takes about 15 seconds, or a few minutes if the GPU is asleep.' : status.llm_enabled ? 'XGBoost raised this alert. Run Llama to find what stands out, with a verdict and cited evidence.' : 'Live reports are off: start the API with V3_LLM_BACKEND set.'}</p>
            <button onClick={() => void runLive()} disabled={!status.llm_enabled || Boolean(busy)} className="rounded-lg bg-[#0877ff] px-4 py-2 text-sm font-bold text-white disabled:opacity-45">{busy === 'llm' ? 'Investigating…' : 'Run live LLM report'}</button></div>}
          <div className="mt-3 rounded-xl bg-[#f5f9fd] p-3">{c.decision
            ? <div className="flex flex-wrap items-center gap-3 text-sm"><span className="rounded-full bg-[#10233d] px-3 py-1 font-bold text-white">{ACTION_TEXT[c.decision.action]}</span><span className="min-w-0 flex-1 truncate text-[#607590]">{c.decision.note || 'no reason given'} · {c.decision.at.replace('T', ' ').slice(5, 16)}</span>
              <button onClick={() => setC({ ...c, decision: null })} className="text-xs font-bold text-[#0877ff]">Change</button><button onClick={nextCase} className="rounded-lg bg-[#0877ff] px-3 py-1.5 text-xs font-bold text-white">Next alert →</button></div>
            : pending ? <form className="flex flex-wrap items-center gap-2" onSubmit={(e) => { e.preventDefault(); void decide(); }}>
              <span className="text-sm font-bold">{ACTIONS.find((a) => a.id === pending)?.label}:</span>
              <input autoFocus value={note} onChange={(e) => setNote(e.target.value)} placeholder="Reason (kept with the decision)" className="h-9 min-w-[200px] flex-1 rounded-lg border border-[#c9d9ea] bg-white px-3 text-sm" />
              <button disabled={busy === 'decide'} className="rounded-lg bg-[#10233d] px-3 py-2 text-xs font-bold text-white">Save</button><button type="button" onClick={() => setPending(null)} className="text-xs font-bold text-[#607590]">Cancel</button></form>
            : <div className="flex flex-wrap items-center gap-2"><span className="mr-1 text-xs font-bold text-[#607590]">Decide</span>{ACTIONS.map((a) => <button key={a.id} onClick={() => setPending(a.id)} className={`rounded-lg px-3 py-1.5 text-xs font-bold ${a.style}`}>{a.label}</button>)}</div>}</div>
          <nav className="mt-4 flex gap-1 overflow-x-auto">{TABS.map((t) => <button key={t.id} onClick={() => setTab(t.id)} className={`whitespace-nowrap border-b-2 px-3 pb-2.5 text-sm font-bold ${tab === t.id ? 'border-[#0877ff] text-[#10233d]' : 'border-transparent text-[#9eb2c9] hover:text-[#48658a]'}`}>{t.label}
            {t.id === 'checks' && c.view.summary.unusual_count ? <span className="ml-1.5 rounded-full bg-[#fff0f2] px-1.5 text-[10px] text-[#c81e3a]">{c.view.summary.unusual_count}</span> : null}
            {t.id === 'ask' && c.chat.length ? <span className="ml-1.5 rounded-full bg-[#eaf3ff] px-1.5 text-[10px] text-[#0877ff]">{c.chat.length / 2}</span> : null}</button>)}</nav>
        </header>

        <div className="p-5">
          {tab === 'overview' && awaitingLlm && <div className="grid gap-4 xl:grid-cols-2">
            <Box title={`XGBoost flagged this payment · score ${Number(c.case.detector.score).toFixed(3)}`}><p className="text-sm leading-6 text-[#304a6b]">Run the live LLM report to see why it was flagged and what stands out.</p></Box>
            <Box title="What Llama will read"><p className="text-sm leading-6 text-[#304a6b]">The payment, the earlier transactions of both accounts and {c.view.summary.checks} checks against normal behaviour. <button onClick={() => setTab('checks')} className="font-bold text-[#0877ff]">See Normal vs now →</button></p><p className="mt-2 text-sm text-[#607590]">What stands out, the verdict, the evidence and the next steps appear here after the run.</p></Box>
          </div>}
          {tab === 'overview' && !awaitingLlm && <div className="grid gap-4 xl:grid-cols-2">
            {c.primary === 'llama-live' ? <LiveStandsOut c={c} busy={busy === 'llm'} onRun={() => void runLive()} />
              : <Box title={`What stands out, most extreme first · ${c.view.summary.unusual_count} of ${c.view.summary.checks} checks`}><Points rows={c.view.summary.unusual} /></Box>}
            <Box title="Next steps">{<ol className="list-decimal space-y-1.5 pl-4 text-sm text-[#10233d]">{c.view.next_steps.map((s) => <li key={s.step}><Rich text={s.step} /></li>)}</ol>}</Box>
            <Box title={'Investigator: evidence for the alert'}><Claims claims={report.supporting} /></Box>
            <Box title="Evidence against, and what looks normal"><Claims claims={report.contradicting} />
              {c.view.summary.normal.length > 0 && <ul className="mt-2 space-y-1 border-t border-[#eef3f9] pt-2 text-sm text-[#304a6b]">{c.view.summary.normal.map((n) => <li key={n.check}><span className="mr-2 inline-block size-2 rounded-full bg-[#10b981]" />{n.check}: <Rich text={n.now} /></li>)}</ul>}
              {report.missing.length > 0 && <><p className="mt-3 text-xs font-bold text-[#607590]">Missing</p><ul className="mt-1 list-disc pl-4 text-sm text-[#304a6b]">{report.missing.map((m) => <li key={m}>{m}</li>)}</ul></>}</Box>
          </div>}

          {tab === 'checks' && <><Checks rows={[...c.view.normal_vs_now].sort((a, b) => ['unusual', 'info', 'normal'].indexOf(a.status) - ['unusual', 'info', 'normal'].indexOf(b.status) || b.severity - a.severity)} />
            <p className="mt-3 text-xs text-[#607590]">This payment against the accounts' own history and the market. Red unusual, grey context, green normal. Computed by code from the case evidence and the account history before the alert; data starts Sep 1.</p></>}

          {tab === 'accounts' && <div className="grid gap-4 xl:grid-cols-[220px_minmax(0,1fr)]">
            <ul className="space-y-0.5 text-sm">{c.view.accounts.map((a) => <li key={a.account}><button onClick={() => setAccount(a.account)} className={`w-full rounded-lg px-2 py-1.5 text-left ${(account || sender) === a.account ? 'bg-[#eaf3ff]' : 'hover:bg-[#f5f9fd]'}`}><span className="block font-mono text-xs font-bold">{a.account}</span><span className="text-[11px] text-[#607590]">{a.role_text}</span></button></li>)}
              {account && !caseAccounts.has(account) && <li><button className="w-full rounded-lg bg-[#eaf3ff] px-2 py-1.5 text-left"><span className="block font-mono text-xs font-bold">{account}</span><span className="text-[11px] text-[#607590]">opened from a link</span></button></li>}</ul>
            <AccountView caseId={c.case_id} id={account || sender} onAsk={askAbout} /></div>}

          {tab === 'network' && <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_280px]"><div><Network net={c.view.network} /><p className="mt-1 text-xs text-[#607590]">Red line: the alert payment. Click an account to open it, a line to see its evidence.</p></div>
            <Box title="Payments shown"><ul className="max-h-[360px] space-y-1.5 overflow-auto text-xs">{c.view.network.edges.map((e, i) => <li key={i} className={`rounded-md px-2 py-1 ${focus === e.evidence_id ? 'bg-[#eaf3ff]' : ''}`}><Acct id={e.from} /> → <Acct id={e.to} /><br /><span className="text-[#607590]">{e.amount != null ? Number(e.amount).toLocaleString() : ''} {e.currency} · {String(e.time ?? '').replace('T', ' ').slice(5, 16)}</span> <Chip id={e.evidence_id} /></li>)}</ul></Box></div>}

          {tab === 'ask' && <Ask caseId={c.case_id} initial={c.chat} mode={status.chat_mode} draft={draft} setDraft={setDraft} suggested={suggestedQuestions(c)} />}

          {tab === 'report' && <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-2 text-xs text-[#607590]"><span className="font-bold text-[#10233d]">{live ? 'Llama dropout, run just now' : c.reports[c.primary]?.label}</span>
              {report.verification && <span className="rounded bg-[#f5f9fd] px-1.5 py-0.5">citations {report.verification.citations_valid}/{report.verification.citations_valid + report.verification.citations_invalid} valid</span>}
              <button onClick={() => void runLive()} disabled={!status.llm_enabled || Boolean(busy)} className="ml-auto rounded-lg border border-[#c9d9ea] px-2 py-1 font-bold text-[#0877ff] disabled:opacity-40">{busy === 'llm' ? 'Investigating…' : awaitingLlm ? 'Run live LLM report' : 'Re-run Llama live'}</button></div>
            {!awaitingLlm && <Box title={`Model's assessment: ${VERDICT[verdict ?? '']?.text ?? verdict} · pattern guess ${report.assessment.pattern.replace(/_/g, ' ').toLowerCase()} (right about half the time) · risk ${report.assessment.risk_level.toLowerCase()}`}>
              <ul className="list-disc pl-4 text-sm text-[#304a6b]">{report.recommended_actions.map((a) => <li key={a}>{a}</li>)}</ul></Box>}
            {awaitingLlm ? <p className="text-sm text-[#607590]">Run the live LLM report to see why this payment was flagged.</p> : <Box title={`Why the detector flagged it · score ${Number(c.case.detector.score).toFixed(3)} (SHAP)`}><ul className="grid gap-1 md:grid-cols-2">{report.why_flagged.detector_explanation.map((w) => <li key={w.feature} className="flex justify-between gap-3 rounded-md bg-[#f8fbff] px-2 py-1 text-xs"><span>{w.plain}</span><span className="font-mono">{w.shap >= 0 ? '+' : ''}{w.shap.toFixed(2)}</span></li>)}</ul></Box>}
            {!awaitingLlm && <Box title="Other investigators on this case"><ul className="space-y-1 text-xs">{Object.entries(c.reports).map(([k, e]) => <li key={k} className="flex items-center gap-2"><Verdict v={e.report.verification?.final_verdict ?? e.report.assessment.verdict} small />{e.label}</li>)}</ul></Box>}
          </div>}

          {evidence && <div className="mt-4 rounded-xl border border-[#c9d9ea] bg-[#f8fbff] p-3"><div className="flex items-center justify-between"><p className="text-xs font-bold text-[#10233d]">{evidence.id} · {evidence.kind.replace(/_/g, ' ')} · as of {evidence.as_of.replace('T', ' ')}</p><button onClick={() => setFocus('')} className="text-xs text-[#607590]">Close</button></div><pre className="mt-2 max-h-56 overflow-auto text-[11px] leading-4 text-[#304a6b]">{JSON.stringify(evidence.data, null, 2)}</pre></div>}
        </div>
      </div>}</section>
      </Ctx.Provider>
    </div>}
  </PageShell>;
}
