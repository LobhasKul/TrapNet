import React, { Suspense, lazy, useEffect, useState } from 'react';
import {
  BarChart3,
  Camera,
  Database,
  Link2,
  MailWarning,
  Network,
  ShieldCheck,
  TrendingUp,
  Wand2,
} from 'lucide-react';
import type { NetworkResponse, OverviewResponse, SampleItem, TabId } from './types';
import { OverviewTab } from './components/OverviewTab';
import { DatasetsTab } from './components/DatasetsTab';
import { AccuracyTab } from './components/AccuracyTab';
import trapnetLogo from './assets/trapnet-logo.png';

const ProfileAnalyzerTab = lazy(() =>
  import('./components/ProfileAnalyzerTab').then((m) => ({ default: m.ProfileAnalyzerTab }))
);
const EmailAnalyzerTab = lazy(() =>
  import('./components/EmailAnalyzerTab').then((m) => ({ default: m.EmailAnalyzerTab }))
);
const ScreenshotLabTab = lazy(() =>
  import('./components/ScreenshotLabTab').then((m) => ({ default: m.ScreenshotLabTab }))
);
const NetworkExplorerTab = lazy(() =>
  import('./components/NetworkExplorerTab').then((m) => ({ default: m.NetworkExplorerTab }))
);
const ForensicsTab = lazy(() =>
  import('./components/ForensicsTab').then((m) => ({ default: m.ForensicsTab }))
);
const GeneratorTab = lazy(() =>
  import('./components/GeneratorTab').then((m) => ({ default: m.GeneratorTab }))
);

const TABS: Array<{ id: TabId; label: string; icon: React.FC<{ className?: string }> }> = [
  { id: 'overview',          label: 'Overview',         icon: BarChart3 },
  { id: 'accuracy',          label: 'Accuracy',         icon: TrendingUp },
  { id: 'datasets',          label: 'Datasets',         icon: Database },
  { id: 'profile-analyzer',  label: 'Profile Analyzer', icon: Link2 },
  { id: 'email-analyzer',    label: 'Email Fraud',      icon: MailWarning },
  { id: 'screenshot-lab',    label: 'Screenshot Lab',   icon: Camera },
  { id: 'network',           label: 'Network',          icon: Network },
  { id: 'forensics',         label: 'Forensics',        icon: ShieldCheck },
  { id: 'generator',         label: 'Generator',        icon: Wand2 },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSamples, setSelectedSamples] = useState<Set<string>>(new Set());
  const [network, setNetwork] = useState<NetworkResponse | null>(null);
  const [netLoading, setNetLoading] = useState(false);
  const [autoRunSignal, setAutoRunSignal] = useState(0);

  useEffect(() => {
    Promise.all([fetch('/api/overview'), fetch('/api/samples')])
      .then(async ([ovRes, sampRes]) => {
        if (ovRes.ok) setOverview(await ovRes.json());
        if (sampRes.ok) {
          const s = await sampRes.json();
          setSamples(s.samples || []);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (activeTab === 'network' && !network && !netLoading) {
      setNetLoading(true);
      fetch('/api/network')
        .then((r) => r.json())
        .then((d) => setNetwork(d))
        .finally(() => setNetLoading(false));
    }
  }, [activeTab, network, netLoading]);

  const toggleSample = (path: string) => {
    setSelectedSamples((prev) => {
      const next = new Set(prev);
      if (next.has(path)) next.delete(path);
      else next.add(path);
      return next;
    });
  };

  const selectAllInstagram = () => {
    setSelectedSamples(
      new Set(samples.filter((s) => s.category === 'real_instagram').map((s) => s.path))
    );
  };

  return (
    <div className="min-h-screen">
      <header
        className="sticky top-0 z-40 border-b backdrop-blur-md"
        style={{ backgroundColor: 'var(--bg-header)', borderColor: 'var(--border-card)' }}
      >
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <img
              src={trapnetLogo}
              alt="TrapNet Logo"
              className="h-10 w-11 rounded-xl border bg-white p-1 object-contain shadow-sm"
              style={{ borderColor: 'var(--border-card)' }}
            />
            <div>
              <h1 className="text-base font-extrabold tracking-tight tn-text-main">TrapNet</h1>
              <p className="text-xs italic font-medium tn-text-muted">
                &ldquo;Where Deception Weaves a Web, We Cast the Net.&rdquo;
              </p>
            </div>
          </div>

          <nav className="flex flex-wrap items-center gap-1.5">
            {TABS.map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setActiveTab(t.id)}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition cursor-pointer ${
                    active
                      ? 'bg-teal-600 text-white shadow-sm shadow-teal-600/25'
                      : 'tn-text-muted hover:bg-teal-500/10'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1440px] px-5 py-6">
        {activeTab === 'overview' && overview && (
          <OverviewTab
            data={overview}
            isDark={false}
            onInspectInstagram={() => {
              selectAllInstagram();
              setActiveTab('screenshot-lab');
              setAutoRunSignal((s) => s + 1);
            }}
            onInspectSample={(samplePath: string) => {
              setSelectedSamples(new Set([samplePath]));
              setActiveTab('screenshot-lab');
              setAutoRunSignal((s) => s + 1);
            }}
          />
        )}
        {activeTab === 'overview' && !overview && (
          <div className="rounded-xl p-8 text-center text-sm tn-card tn-text-muted">
            Loading TrapNet benchmark results...
          </div>
        )}

        <Suspense
          fallback={
            <div className="rounded-xl p-8 text-center text-sm tn-card tn-text-muted">
              Loading module...
            </div>
          }
        >
          {activeTab === 'datasets' && <DatasetsTab />}

          {activeTab === 'accuracy' && <AccuracyTab />}

          {activeTab === 'profile-analyzer' && <ProfileAnalyzerTab />}

          {activeTab === 'email-analyzer' && <EmailAnalyzerTab />}

          {activeTab === 'screenshot-lab' && (
            <ScreenshotLabTab
              samples={samples}
              selectedSamples={selectedSamples}
              isDark={false}
              onToggleSample={toggleSample}
              onSelectAllInstagram={selectAllInstagram}
              onClear={() => setSelectedSamples(new Set())}
              autoRunSignal={autoRunSignal}
            />
          )}

          {activeTab === 'network' && (
            <NetworkExplorerTab network={network} loading={netLoading} isDark={false} />
          )}

          {activeTab === 'forensics' && overview && <ForensicsTab data={overview} isDark={false} />}

          {activeTab === 'generator' && <GeneratorTab />}
        </Suspense>
      </main>
    </div>
  );
}

export default App;
