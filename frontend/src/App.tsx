import React, { Suspense, lazy, useEffect, useState } from 'react';
import {
  BarChart3,
  Database,
  Network,
  Search,
  ShieldCheck,
  TrendingUp,
  Wand2,
} from 'lucide-react';
import type { NetworkResponse, OverviewResponse, SampleItem, TabId } from './types';
import { OverviewTab } from './components/OverviewTab';
import { DatasetsTab } from './components/DatasetsTab';
import { AccuracyTab } from './components/AccuracyTab';
import { InvestigateTab } from './components/InvestigateTab';
import trapnetLogo from './assets/trapnet-logo.png';

const NetworkExplorerTab = lazy(() =>
  import('./components/NetworkExplorerTab').then((m) => ({ default: m.NetworkExplorerTab }))
);
const ForensicsTab = lazy(() =>
  import('./components/ForensicsTab').then((m) => ({ default: m.ForensicsTab }))
);
const GeneratorTab = lazy(() =>
  import('./components/GeneratorTab').then((m) => ({ default: m.GeneratorTab }))
);

// ── 6 clean top-level tabs ────────────────────────────────────────────────────
const TABS: Array<{ id: TabId; label: string; icon: React.FC<{ className?: string }>; desc: string }> = [
  { id: 'overview',   label: 'Overview',    icon: BarChart3,   desc: 'How TrapNet works & live results' },
  { id: 'accuracy',   label: 'Accuracy',    icon: TrendingUp,  desc: 'Synthetic vs real-world performance' },
  { id: 'investigate',label: 'Investigate', icon: Search,      desc: 'Check a profile, email, or screenshot' },
  { id: 'datasets',   label: 'Datasets',    icon: Database,    desc: 'Research datasets powering TrapNet' },
  { id: 'network',    label: 'Network',     icon: Network,     desc: 'Live bot network graph explorer' },
  { id: 'forensics',  label: 'Forensics',   icon: ShieldCheck, desc: 'Impersonators, bridges & comments' },
  { id: 'generator',  label: 'Generator',   icon: Wand2,       desc: 'Generate synthetic test worlds' },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSamples, setSelectedSamples] = useState<Set<string>>(new Set());
  const [network, setNetwork] = useState<NetworkResponse | null>(null);
  const [netLoading, setNetLoading] = useState(false);
  const [autoRunSignal, setAutoRunSignal] = useState(0);
  const [liveVersion, setLiveVersion] = useState(0);

  const refreshOverview = () => {
    fetch('/api/overview')
      .then(async (ovRes) => {
        if (ovRes.ok) setOverview(await ovRes.json());
      })
      .catch(() => {});
  };

  const notifyInvestigated = () => {
    setLiveVersion(v => v + 1);
    refreshOverview();
  };

  useEffect(() => {
    Promise.all([fetch('/api/overview'), fetch('/api/samples')])
      .then(async ([ovRes, sampRes]) => {
        if (ovRes.ok) setOverview(await ovRes.json());
        if (sampRes.ok) setSamples((await sampRes.json()).samples || []);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (activeTab === 'network' && !network && !netLoading) {
      setNetLoading(true);
      fetch('/api/network').then(r => r.json()).then(setNetwork).finally(() => setNetLoading(false));
    }
  }, [activeTab, network, netLoading]);

  const toggleSample = (path: string) =>
    setSelectedSamples(prev => { const n = new Set(prev); n.has(path) ? n.delete(path) : n.add(path); return n; });

  const selectAllInstagram = () =>
    setSelectedSamples(new Set(samples.filter(s => s.category === 'real_instagram').map(s => s.path)));

  const goInvestigateScreenshot = (samplePath?: string) => {
    if (samplePath) setSelectedSamples(new Set([samplePath]));
    else selectAllInstagram();
    setActiveTab('investigate');
    setAutoRunSignal(s => s + 1);
  };

  return (
    <div className="min-h-screen">
      {/* ── Header ──────────────────────────────────────────────────────────── */}
      <header className="sticky top-0 z-40 border-b backdrop-blur-md"
        style={{ backgroundColor: 'var(--bg-header)', borderColor: 'var(--border-card)' }}>
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-3">

          {/* Logo */}
          <div className="flex items-center gap-3">
            <img src={trapnetLogo} alt="TrapNet Logo"
              className="h-10 w-11 rounded-xl border bg-white p-1 object-contain shadow-sm"
              style={{ borderColor: 'var(--border-card)' }} />
            <div>
              <h1 className="text-base font-extrabold tracking-tight tn-text-main">TrapNet</h1>
              <p className="text-xs italic font-medium tn-text-muted">
                &ldquo;Where Deception Weaves a Web, We Cast the Net.&rdquo;
              </p>
            </div>
          </div>

          {/* Nav */}
          <nav className="flex flex-wrap items-center gap-1.5">
            {TABS.map(t => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button key={t.id} type="button" onClick={() => setActiveTab(t.id)}
                  title={t.desc}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                    active ? 'bg-teal-600 text-white shadow-sm' : 'tn-text-muted hover:bg-teal-500/10'
                  }`}>
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* ── Main ────────────────────────────────────────────────────────────── */}
      <main className="mx-auto max-w-[1440px] px-5 py-6">

        {/* Overview */}
        {activeTab === 'overview' && (
          overview
            ? <OverviewTab data={overview} isDark={false}
                onInspectInstagram={() => goInvestigateScreenshot()}
                onInspectSample={(p) => goInvestigateScreenshot(p)}
                onResetLive={async () => {
                  await fetch('/api/live-activity', { method: 'DELETE' });
                  notifyInvestigated();
                }} />
            : <div className="rounded-xl p-10 text-center text-sm tn-card tn-text-muted">Loading results…</div>
        )}

        <Suspense fallback={<div className="rounded-xl p-8 text-center text-sm tn-card tn-text-muted">Loading…</div>}>

          {activeTab === 'accuracy' && <AccuracyTab liveVersion={liveVersion} onLiveChanged={refreshOverview} />}

          {activeTab === 'investigate' && (
            <InvestigateTab
              samples={samples}
              selectedSamples={selectedSamples}
              onToggleSample={toggleSample}
              onSelectAllInstagram={selectAllInstagram}
              onClear={() => setSelectedSamples(new Set())}
              autoRunSignal={autoRunSignal}
              onInvestigated={notifyInvestigated}
            />
          )}

          {activeTab === 'datasets' && <DatasetsTab />}

          {activeTab === 'network' && <NetworkExplorerTab network={network} loading={netLoading} isDark={false} />}

          {activeTab === 'forensics' && overview && <ForensicsTab data={overview} isDark={false} />}

          {activeTab === 'generator' && <GeneratorTab />}

        </Suspense>
      </main>
    </div>
  );
}

export default App;
