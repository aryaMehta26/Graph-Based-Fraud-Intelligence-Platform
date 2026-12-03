import { useEffect, useState } from 'react';
import OverviewPage from './pages/OverviewPage';
import TransactionsPage from './pages/TransactionsPage';
import GraphPage from './pages/GraphPage';
import LLMPage from './pages/LLMPage';
import ModelCompPage from './pages/ModelCompPage';
import ReportsPage from './pages/ReportsPage';
import InvestigatorV3Page from './pages/InvestigatorV3Page';
import CaseWorkflowPage from './pages/CaseWorkflowPage';

type Page = 'cases' | 'overview' | 'transactions' | 'graph' | 'llm' | 'v3' | 'reports' | 'modelcomp';
type NavItem = { id: Page; label: string; description: string; icon: string };

// Overview is the landing page. The case workspace stays available as the
// investigation path, while the older investigator routes remain available for
// backwards-compatible links.
const navGroups: { label: string; items: NavItem[] }[] = [
  {
    label: 'Monitor',
    items: [
      { id: 'overview', label: 'Overview', description: 'Pipeline health at a glance', icon: '▦' },
      { id: 'transactions', label: 'Transactions', description: 'Review detector alerts', icon: '⇄' },
      { id: 'graph', label: 'Network', description: 'Trace connected accounts', icon: '⌘' },
      { id: 'modelcomp', label: 'Model comparison', description: 'Metrics and thresholds', icon: '▥' },
      { id: 'reports', label: 'Reports', description: 'Saved investigation outputs', icon: '▤' },
    ],
  },
  {
    label: 'Investigate',
    items: [
      { id: 'cases', label: 'Cases', description: 'Queue → review → decision', icon: '◉' },
    ],
  },
];

const allPages: Page[] = ['cases', 'overview', 'transactions', 'graph', 'llm', 'v3', 'modelcomp', 'reports'];

const pageFromHash = (): Page => {
  const value = window.location.hash.replace(/^#\//, '').split('/')[0];
  return allPages.includes(value as Page) ? value as Page : 'overview';
};

function Sidebar({ current, onNavigate }: { current: Page; onNavigate: (page: Page) => void }) {
  const active = current === 'llm' || current === 'v3' ? 'cases' : current;
  const revealText = 'opacity-0 transition-opacity duration-150 group-hover/sidebar:opacity-100';
  const panel = 'absolute inset-y-0 left-0 z-50 flex w-16 flex-col overflow-hidden bg-[#071a30] px-2 py-5 text-white shadow-[8px_0_24px_rgba(7,26,48,0.12)] transition-[width] duration-200 group-hover/sidebar:w-[252px]';

  return <aside className="group/sidebar relative h-full w-16 shrink-0" aria-label="Dashboard navigation">
    <div className={panel}>
    <button className="mb-6 flex min-w-[220px] items-center gap-3 rounded-xl px-2 text-left transition-colors hover:bg-[#102b49]" onClick={() => onNavigate('overview')} aria-label="Open overview" title="Open overview">
      <span className="grid size-10 place-items-center rounded-xl bg-[#0877ff] text-lg font-extrabold shadow-[0_8px_22px_rgba(8,119,255,0.25)]">FI</span>
      <span className={revealText}><strong className="block text-sm">Fraud Intelligence</strong><small className="text-[10px] text-[#9eb2c9]">AML Investigation Platform</small></span>
    </button>

    <div className="mb-6 max-h-0 min-w-[220px] overflow-hidden rounded-2xl border border-transparent bg-[#0b2847] px-3 py-0 opacity-0 transition-all duration-200 group-hover/sidebar:max-h-40 group-hover/sidebar:border-[#21415f] group-hover/sidebar:py-3 group-hover/sidebar:opacity-100">
      <p className={`text-[10px] font-extrabold uppercase tracking-[0.16em] text-[#70b2ff] ${revealText}`}>Case-first workspace</p>
      <p className={`mt-1 text-xs leading-5 text-[#c1d1e2] ${revealText}`}>Start with an alert and keep its evidence, accounts, questions, and decision together.</p>
    </div>

    <nav className="min-h-0 flex-1 space-y-6 overflow-y-auto" aria-label="Main navigation">
      {navGroups.map((group) => <div key={group.label}>
        <p className={`mb-2 px-3 text-[10px] font-extrabold uppercase tracking-[0.16em] text-[#6f8aa7] ${revealText}`}>{group.label}</p>
        <div className="space-y-1.5">
          {group.items.map((item) => <button key={item.id} onClick={() => onNavigate(item.id)} aria-current={active === item.id ? 'page' : undefined} title={item.label}
            className={`flex min-w-[220px] w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${active === item.id ? 'bg-[#0877ff] text-white shadow-lg hover:bg-[#2a8cff]' : 'text-[#b5c5d8] hover:bg-[#102b49] hover:text-white'}`}>
            <span className={`grid size-8 shrink-0 place-items-center rounded-lg text-base ${active === item.id ? 'bg-white/15' : 'bg-[#0c2743]'}`}>{item.icon}</span>
            <span className={`min-w-0 ${revealText}`}><strong className="block truncate text-sm">{item.label}</strong><small className={`block truncate text-[10px] ${active === item.id ? 'text-[#dcecff]' : 'text-[#7f9ab7]'}`}>{item.description}</small></span>
          </button>)}
        </div>
      </div>)}
    </nav>

    <div className={`mt-5 min-w-[220px] rounded-xl border border-[#26425f] p-3 text-[11px] text-[#9eb2c9] ${revealText}`}>
      <p className="font-bold uppercase tracking-[0.12em] text-[#6f8aa7]">Data source</p>
      <p className="mt-1 font-semibold text-white">Existing pipeline artifacts</p>
      <p className="mt-0.5">Refresh with the local launcher</p>
    </div>
    </div>
  </aside>;
}

export default function App() {
  const [current, setCurrent] = useState<Page>(pageFromHash);

  useEffect(() => {
    const onChange = () => setCurrent(pageFromHash());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);

  const navigate = (page: Page) => {
    window.location.hash = `#/${page}`;
    setCurrent(page);
  };

  const content: Record<Page, React.ReactElement> = {
    cases: <CaseWorkflowPage />,
    overview: <OverviewPage />,
    transactions: <TransactionsPage />,
    graph: <GraphPage />,
    llm: <LLMPage />,
    v3: <InvestigatorV3Page />,
    modelcomp: <ModelCompPage />,
    reports: <ReportsPage />,
  };

  return <div className="flex h-screen min-h-0 w-screen overflow-hidden">
    <Sidebar current={current} onNavigate={navigate} />
    <main id="dashboard-scroll" className="min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden" tabIndex={-1}>{content[current]}</main>
  </div>;
}
