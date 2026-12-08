import { useMemo } from 'react';
import type { V3Net } from '../data/v3';

// Accounts and payments around an alert (or around one account, role "account"). Used by Cases > Network and the Network page.
export default function CaseNetwork({ net, focus = '', onFocus, onAccount }: { net: V3Net; focus?: string; onFocus: (id: string) => void; onAccount: (id: string) => void }) {
  const pos = useMemo(() => {
    const groups: Record<string, string[]> = {};
    net.nodes.forEach((n) => { (groups[n.role] ??= []).push(n.id); });
    const p: Record<string, [number, number]> = {};
    const spread = (ids: string[] | undefined, fn: (t: number) => [number, number]) => (ids ?? []).forEach((id, i, all) => { p[id] = fn(all.length === 1 ? 0.5 : i / (all.length - 1)); });
    spread(groups.account, () => [310, 160]); spread(groups.paid_it, (t) => [90, 25 + t * 250]); spread(groups.both, (t) => [200 + t * 220, 285]); spread(groups.it_paid, (t) => [530, 25 + t * 250]);
    spread(groups.sender, () => [190, 160]); spread(groups.receiver, () => [430, 160]);
    spread(groups.sender_paid, (t) => [110 + t * 400, 40]);
    spread(groups.receiver_paid_by, (t) => [110 + t * 400, 285]);
    spread(groups.upstream, (t) => [40, 80 + t * 160]);
    spread([...(groups.downstream ?? []), ...(groups.other ?? [])], (t) => [590, 60 + t * 200]);
    return p;
  }, [net]);
  return <svg viewBox="0 0 640 320" className="h-auto w-full" role="img" aria-label="Accounts around this alert">
    <defs>{['#9eb2c9', '#0877ff', '#c81e3a'].map((c) => <marker key={c} id={`a${c.slice(1)}`} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill={c} /></marker>)}</defs>
    {net.edges.map((e, i) => {
      const a = pos[e.from], b = pos[e.to]; if (!a || !b) return null;
      const on = focus === e.evidence_id, alert = e.evidence_id === 'ev_alert', col = on ? '#0877ff' : alert ? '#c81e3a' : '#9eb2c9';
      const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1, r = 20;
      return <g key={i} onClick={() => onFocus(on ? '' : e.evidence_id)} className="cursor-pointer">
        <title>{`${e.from} → ${e.to} · ${e.amount != null ? Number(e.amount).toLocaleString() : ''} ${e.currency ?? ''} · ${String(e.time ?? '').replace('T', ' ')} · ${e.evidence_id}`}</title>
        <line x1={a[0] + dx / L * r} y1={a[1] + dy / L * r} x2={b[0] - dx / L * r} y2={b[1] - dy / L * r} stroke="transparent" strokeWidth="10" />
        <line x1={a[0] + dx / L * r} y1={a[1] + dy / L * r} x2={b[0] - dx / L * r} y2={b[1] - dy / L * r} stroke={on || alert ? col : '#cfdbe8'} strokeWidth={on || alert ? 2.5 : 1.3} markerEnd={`url(#a${col.slice(1)})`} />
      </g>;
    })}
    {net.nodes.map((n) => { const p = pos[n.id]; if (!p) return null; const main = ['sender', 'receiver', 'account'].includes(n.role);
      return <g key={n.id} onClick={() => onAccount(n.id)} className="cursor-pointer"><title>{`${n.id} · click to open the account`}</title>
        <circle cx={p[0]} cy={p[1]} r={main ? 18 : 11} fill={n.role === 'sender' ? '#c81e3a' : n.role === 'receiver' ? '#10233d' : n.role === 'account' ? '#0877ff' : '#ffffff'} stroke={main ? '#ffffff' : '#9eb2c9'} strokeWidth="2" />
        <text x={p[0]} y={p[1] + (main ? 32 : 24)} textAnchor="middle" fontSize="10" fill="#304a6b" style={{ paintOrder: 'stroke', stroke: '#fff', strokeWidth: 3 }}>{n.id}{main ? ` · ${n.role === 'account' ? 'selected' : n.role}` : ''}</text></g>; })}
  </svg>;
}
