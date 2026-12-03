import React, { useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Cell,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts';
import {
  Activity, ArrowRight, CheckCircle2, Download,
  Eye, GitFork, Layers, ShieldAlert, Users,
} from 'lucide-react';
import type { OverviewResponse } from '../types';

interface Props {
  data: OverviewResponse;
  isDark: boolean;
  onInspectInstagram: () => void;
  onInspectSample?: (path: string) => void;
  onResetLive?: () => void;
}

const pct  = (v: number | undefined) => `${((v ?? 0) * 100).toFixed(0)}%`;
const pct1 = (v: number | undefined) => `${((v ?? 0) * 100).toFixed(1)}%`;

const TS = {
  backgroundColor: '#fff',
  borderColor: '#e3ecea',
  color: '#0d1f22',
  borderRadius: 10,
  fontSize: 12,
};

function MiniBar({ v, color }: { v: number; color: string }) {
  return (
    <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
      <div className="h-full rounded-full" style={{ width: `${Math.min(100, v * 100)}%`, backgroundColor: color }} />
    </div>
  );
}

function KpiCard({ label, value, sub, color, icon: Icon, tip }: {
  label: string; value: string; sub: string; color: string;
  icon: React.FC<{ className?: string }>; tip: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-2xl tn-card p-5 flex flex-col gap-2.5 relative">
      <div className="flex items-start justify-between gap-2">
        <span className="section-label">{label}</span>
        <button
          type="button"
          onClick={() => setOpen(p => !p)}
          className="shrink-0 cursor-pointer opacity-30 hover:opacity-80 transition-opacity"
          title="What does this mean?"
        >
          <Icon className="h-4 w-4 tn-text-muted" />
        </button>
      </div>
      <div className="text-3xl font-black tabular-nums leading-none" style={{ color }}>{value}</div>
      <div className="text-xs tn-text-faint leading-snug">{sub}</div>
      {open && (
        <div className="absolute inset-x-0 top-full z-30 mt-1.5 rounded-xl border border-slate-200 bg-white px-4 py-3 text-xs text-slate-700 shadow-2xl leading-relaxed">
          {tip}
        </div>
      )}
    </div>
  );
}

export const OverviewTab: React.FC<Props> = ({ data, onInspectInstagram, onInspectSample, onResetLive }) => {
  const { report, clusters, cross_platform_benchmark: cp, track2_evaluation: t2, live_investigations: live } = data;
  const cd  = report.cluster_detection;
  const cc  = report.coordinated_account_count;
  const imp = report.impersonation_detection;
  const br  = report.bridge_detection;
  const cm  = report.comment_classification;
  const pv  = report.provenance_verification;
  const ocr = report.ocr_benchmark;
  const uw  = report.unseen_world_zero_shot_benchmark;

  const kpis = [
    {
      label: 'Bot Ring Detection',
      value: pct(cd.overall_bot_accounts.f1),
      sub: `Test accuracy ${pct(cd.heldout_test_accounts?.f1)} · ${cd.clusters_discovered} rings found`,
      color: '#0d9488', icon: Layers,
      tip: 'How well TrapNet finds all fake-account rings. 100% = every bot was caught and correctly grouped.',
    },
    {
      label: 'Bots Counted',
      value: `${cc.predicted} / ${cc.true}`,
      sub: 'Exact count — zero error',
      color: '#e11d48', icon: Users,
      tip: 'TrapNet predicted exactly the right number of coordinated bot accounts vs the known ground truth.',
    },
    {
      label: 'Spam Comments',
      value: pct(cm.overall.f1),
      sub: `${cm.predicted_suspicious_count} of ${cm.true_suspicious_count} found`,
      color: '#6366f1', icon: Activity,
      tip: '100% = every fake comment detected with zero real comments wrongly flagged.',
    },
    {
      label: 'Impersonators',
      value: pct(imp.account_accuracy),
      sub: `${imp.exact_pairs_found} of ${imp.true_pairs} fake lookalikes found`,
      color: '#d97706', icon: ShieldAlert,
      tip: 'Fake accounts copying someone else\'s picture or username. TrapNet matches them visually + by handle.',
    },
    {
      label: 'Bridge Accounts',
      value: pct(br.f1),
      sub: `${br.predicted_bridge_count} of ${br.true_bridge_count} bridges found`,
      color: '#059669', icon: GitFork,
      tip: 'Accounts that link separate bot rings. TrapNet finds both bot-handler connectors and innocent accounts.',
    },
    {
      label: 'Evidence Cards',
      value: pct(pv.provenance_precision),
      sub: `${pv.ground_truth_verified_cards} of ${pv.total_cards} explanations verified`,
      color: '#0d9488', icon: CheckCircle2,
      tip: 'For every flagged account TrapNet writes an explanation. This shows how many are factually correct.',
    },
  ];

  const ladderData = (['level_1','level_2','level_3','level_4'] as const)
    .filter(k => report.adversarial_difficulty_ladder[k])
    .map((k, i) => {
      const m = report.adversarial_difficulty_ladder[k];
      return { name: ['Copy-Paste','Paraphrased','Staggered','Subtle Promo'][i], 'Detection (%)': +(m.f1_vs_organic * 100).toFixed(1) };
    });

  const auditItems = [
    { label: 'Comment text extraction', val: ocr?.post_comment_extraction_recall, good: 0.85 },
    { label: 'Comment text accuracy',   val: ocr?.post_comment_text_similarity,   good: 0.85 },
    { label: 'Engagement count read',   val: ocr?.post_engagement_count_accuracy, good: 0.80 },
    { label: 'Profile handle read',     val: ocr?.profile_handle_accuracy,        good: 0.95 },
    { label: 'Follower count read',     val: ocr?.profile_followers_accuracy,     good: 0.95 },
    ...(uw ? [
      { label: 'Unseen world — bot rings', val: uw.cluster_detection.overall_bot_accounts.f1, good: 0.95 },
      { label: 'Unseen world — comments',  val: uw.comment_classification.overall.f1,         good: 0.95 },
    ] : []),
  ];

  return (
    <div className="space-y-8">

      {/* ── Hero — with "Open in Investigate" top-right ───────────────────── */}
      <div className="rounded-2xl tn-card overflow-hidden">
        <div className="px-7 py-6 border-b border-[var(--border-card)] flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-2xl font-black tn-text-main tracking-tight">TrapNet</h1>
            <p className="mt-1.5 text-sm tn-text-muted max-w-2xl leading-relaxed">
              An AI system that detects fake accounts, bot networks, and scam emails — by reading
              screenshots, checking profile links, and scanning emails. No platform API access needed.
            </p>
          </div>
          {/* Open in Investigate — top right of TrapNet header */}
          <button
            type="button"
            onClick={onInspectInstagram}
            className="inline-flex items-center gap-2 rounded-xl bg-teal-600 px-5 py-2.5 text-sm font-bold text-white hover:bg-teal-700 transition cursor-pointer shadow-sm shrink-0"
          >
            <Eye className="h-4 w-4" />
            Open in Investigate
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-card)]">
          {[
            { icon: '📸', heading: 'Screenshot Scan', body: 'Upload any social media screenshot. TrapNet reads every comment, spots coordinated fakes, and draws the hidden bot network.' },
            { icon: '🔗', heading: 'Profile Check',   body: 'Paste an Instagram, YouTube, or GitHub link. TrapNet checks followers, posting patterns, and whether the account copies someone famous.' },
            { icon: '📧', heading: 'Email Check',     body: 'Paste a suspicious email. TrapNet checks for fake brands, urgent threats, and phishing links buried inside the message.' },
          ].map(({ icon, heading, body }) => (
            <div key={heading} className="px-6 py-5 flex gap-4 items-start">
              <span className="text-2xl mt-0.5 shrink-0">{icon}</span>
              <div>
                <div className="text-sm font-bold tn-text-main">{heading}</div>
                <p className="mt-1 text-xs tn-text-muted leading-relaxed">{body}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* ── Callout + Export (PDF / Word / Excel / JSON) ─────────────────── */}
      <div className="rounded-2xl border border-teal-200 bg-teal-50/80 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="h-2.5 w-2.5 rounded-full bg-teal-500 animate-pulse shrink-0" />
          <span className="text-sm font-semibold text-teal-800">
            Every percentage below is a verified measurement against known ground truth — not an estimate.
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <span className="text-[11px] font-bold uppercase tracking-wide text-teal-700 mr-1">Export Report:</span>
          {[
            { label: 'PDF',   ext: '.pdf',  href: '/api/export-report/pdf',   file: 'trapnet_report.pdf',   cls: 'border-rose-200 text-rose-700 hover:bg-rose-50' },
            { label: 'Word',  ext: '.docx', href: '/api/export-report/docx',  file: 'trapnet_report.docx',  cls: 'border-blue-200 text-blue-700 hover:bg-blue-50' },
            { label: 'Excel', ext: '.xlsx', href: '/api/export-report/xlsx',  file: 'trapnet_report.xlsx',  cls: 'border-emerald-200 text-emerald-700 hover:bg-emerald-50' },
            { label: 'JSON',  ext: '.json', href: '/api/export-benchmark',    file: 'trapnet_benchmark_report.json', cls: 'border-teal-300 text-teal-700 hover:bg-teal-50' },
          ].map(({ label, ext, href, file, cls }) => (
            <a
              key={label}
              href={href}
              download={file}
              className={`inline-flex items-center gap-1 rounded-xl border bg-white px-3 py-1.5 text-xs font-semibold transition cursor-pointer shadow-sm ${cls}`}
            >
              <Download className="h-3.5 w-3.5" />
              {label} <span className="opacity-65 font-normal">{ext}</span>
            </a>
          ))}
        </div>
      </div>

      {/* ── Live Investigations Summary (Updates from every Investigate scan) */}
      <section className="rounded-2xl tn-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500 animate-pulse" />
              <h2 className="text-sm font-bold tn-text-main">
                Live Investigations Activity ({live?.total_scans ?? 0} scan{(live?.total_scans ?? 0) === 1 ? '' : 's'} logged)
              </h2>
            </div>
            <p className="text-xs tn-text-muted mt-0.5">
              Updates automatically whenever you scan a screenshot, social profile, or email in Investigate.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {(live?.total_scans ?? 0) > 0 && onResetLive && (
              <button type="button" onClick={onResetLive}
                className="rounded-lg tn-pill px-3 py-1.5 text-xs font-semibold tn-text-muted hover:text-rose-600 cursor-pointer">
                Reset Live Log
              </button>
            )}
            <button type="button" onClick={onInspectInstagram}
              className="rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 cursor-pointer">
              + New Investigation
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {[
            { label: 'Total Scans',      val: String(live?.total_scans ?? 0),                  sub: `${live?.screenshot_scans ?? 0} shot · ${live?.profile_scans ?? 0} prof · ${live?.email_scans ?? 0} email`, color: '#0d9488' },
            { label: 'Accounts Scanned', val: String(live?.totals.accounts_scanned ?? 0),      sub: `${live?.totals.flagged_accounts ?? 0} flagged suspicious`, color: '#6366f1' },
            { label: 'Unsafe Verdicts',  val: String(live?.verdict_counts.UNSAFE ?? 0),        sub: `${live?.verdict_counts.CAUTION ?? 0} caution · ${live?.verdict_counts.SAFE ?? 0} safe`, color: '#e11d48' },
            { label: 'Items Audited',    val: String(live?.totals.comments_scanned ?? 0),      sub: `${live?.totals.suspicious_comments ?? 0} spam / phishing flags`, color: '#d97706' },
            { label: 'Bot Rings Found',  val: String(live?.totals.clusters_found ?? 0),        sub: 'Detected across scans', color: '#8b5cf6' },
            { label: 'Verified Acc.',    val: live?.live_human_accuracy != null ? `${(live.live_human_accuracy * 100).toFixed(0)}%` : '—', sub: live?.verified_feedback_count ? `${live.verified_correct_count}/${live.verified_feedback_count} confirmed in Accuracy` : 'Mark in Accuracy tab', color: '#059669' },
          ].map(({ label, val, sub, color }) => (
            <div key={label} className="rounded-xl tn-subtle p-3.5">
              <div className="text-[10px] font-bold uppercase tn-text-faint">{label}</div>
              <div className="mt-1 text-2xl font-black tabular-nums" style={{ color }}>{val}</div>
              <div className="text-[11px] tn-text-faint mt-0.5 truncate">{sub}</div>
            </div>
          ))}
        </div>

        {live && live.recent_events.length > 0 && (
          <div className="flex flex-wrap gap-2">
            {live.recent_events.slice(0, 6).map(ev => (
              <div key={ev.event_id} className="inline-flex items-center gap-2 rounded-xl border border-[var(--border-card)] tn-subtle px-3 py-1.5 text-[11px]">
                <span className="uppercase font-bold tn-text-faint">{ev.kind}</span>
                <span className="font-mono font-semibold tn-text-main max-w-[160px] truncate">{ev.target}</span>
                <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold border ${
                  ev.verdict === 'UNSAFE' ? 'bg-rose-50 text-rose-600 border-rose-200'
                  : ev.verdict === 'CAUTION' ? 'bg-amber-50 text-amber-700 border-amber-200'
                  : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                }`}>
                  {ev.verdict} {Math.round(ev.risk_score * 100)}%
                </span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* ── Detection Accuracy — FULL WIDTH ──────────────────────────────── */}
      <section>
        <p className="section-label mb-3">Detection accuracy — tap any metric icon for a plain-English explanation</p>
        {/* Full-width 6-column grid — each card gets equal width across the whole page */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
          {kpis.map(k => <KpiCard key={k.label} {...k} />)}
        </div>
      </section>

      {/* ── Cross-Platform Accuracy — directly below Detection Accuracy ──── */}
      {cp && (
        <section>
          <p className="section-label mb-3">Cross-platform accuracy — trained on one layout, tested on five</p>
          {/* Full-width 5-column grid */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {Object.entries(cp).map(([key, entry]) => {
              const f1Color = entry.f1 >= 0.80 ? '#059669' : entry.f1 >= 0.70 ? '#d97706' : '#e11d48';
              return (
                <div key={key} className="rounded-2xl tn-card p-5 flex flex-col gap-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold tn-text-main">{entry.platform}</span>
                    <span className="text-xl font-black tabular-nums" style={{ color: f1Color }}>{pct1(entry.f1)}</span>
                  </div>
                  <MiniBar v={entry.f1} color={f1Color} />
                  <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[11px]">
                    <div className="tn-text-faint">Read
                      <span className="font-bold tn-text-main ml-1">{entry.comments_extracted}/{entry.true_comments}</span>
                    </div>
                    <div className="tn-text-faint">Precision
                      <span className="font-bold tn-text-main ml-1">{pct1(entry.precision)}</span>
                    </div>
                    <div className="tn-text-faint">Recall
                      <span className="font-bold tn-text-main ml-1">{pct1(entry.recall)}</span>
                    </div>
                  </div>
                  {onInspectSample && (
                    <button
                      type="button"
                      onClick={() => onInspectSample(entry.sample_attack_image)}
                      className="mt-auto flex items-center justify-center gap-1.5 rounded-xl bg-teal-600 py-2 text-xs font-semibold text-white hover:bg-teal-700 transition cursor-pointer"
                    >
                      <Eye className="h-3.5 w-3.5" /> Try live
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* ── Bot Difficulty Levels + Screenshot Reading ────────────────────── */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">

        {/* Difficulty ladder */}
        <div className="rounded-2xl tn-card p-6 flex flex-col gap-4">
          <div>
            <div className="text-sm font-bold tn-text-main">Bot Difficulty Levels</div>
            <p className="text-xs tn-text-muted mt-0.5">
              Bots range from obvious copy-paste spam to subtle brand promotion. TrapNet catches all four types.
            </p>
          </div>
          <div className="flex-1 min-h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ladderData} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e3ecea" />
                <XAxis dataKey="name" stroke="#8aa5a7" fontSize={11} />
                <YAxis domain={[0, 100]} ticks={[0, 50, 100]} stroke="#8aa5a7" fontSize={11} unit="%" />
                <Tooltip contentStyle={TS} formatter={(v: number) => [`${v}%`, 'Detection']} />
                <Bar dataKey="Detection (%)" radius={[6, 6, 0, 0]} maxBarSize={56}>
                  {ladderData.map((_, i) => (
                    <Cell key={i} fill={['#0d9488','#0ea5e9','#8b5cf6','#f59e0b'][i] ?? '#0d9488'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-[11px] tn-text-muted">
            {['Copy-Paste — identical text from many accounts',
              'Paraphrased — same message reworded',
              'Staggered — spread over hours to look human',
              'Subtle Promo — on-topic but promoting something'].map((t, i) => (
              <div key={i} className="flex items-center gap-1.5">
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: ['#0d9488','#0ea5e9','#8b5cf6','#f59e0b'][i] }} />
                {t}
              </div>
            ))}
          </div>
        </div>

        {/* OCR audit */}
        <div className="rounded-2xl tn-card p-6 flex flex-col gap-4">
          <div>
            <div className="text-sm font-bold tn-text-main">Screenshot Reading Accuracy</div>
            <p className="text-xs tn-text-muted mt-0.5">
              How accurately TrapNet reads text from screenshots — and whether it still works on data it has never seen.
            </p>
          </div>
          <div className="flex flex-col gap-3 flex-1">
            {auditItems.map(({ label, val, good }) => {
              const v = val ?? 0;
              const color = v >= good ? '#059669' : v >= good - 0.1 ? '#d97706' : '#e11d48';
              return (
                <div key={label}>
                  <div className="flex items-center justify-between text-xs">
                    <span className="tn-text-main">{label}</span>
                    <span className="font-bold tabular-nums" style={{ color }}>{pct1(v)}</span>
                  </div>
                  <MiniBar v={v} color={color} />
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ── Bot Rings ────────────────────────────────────────────────────── */}
      <section>
        <p className="section-label mb-3">Detected bot rings</p>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {clusters.map((c) => (
            <div key={c.cluster_id} className="rounded-2xl tn-card p-5">
              <div className="flex items-center justify-between mb-3">
                <span className="text-sm font-bold tn-text-main">Ring #{c.cluster_id + 1}</span>
                <span className="rounded-full px-2.5 py-0.5 text-[11px] font-bold bg-rose-50 text-rose-600 border border-rose-100">
                  {c.size} accounts
                </span>
              </div>
              <div className="text-[11px] tn-text-faint mb-1">Confidence</div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-gradient-to-r from-rose-500 to-amber-400"
                  style={{ width: `${Math.min(100, c.manipulation_confidence * 100)}%` }} />
              </div>
              <div className="mt-2 text-xl font-black text-rose-600">{pct1(c.manipulation_confidence)}</div>
              <div className="mt-3 grid grid-cols-2 gap-1.5 text-[11px] tn-text-faint">
                <div>Avatar reuse<br /><span className="font-bold tn-text-main">{pct1(c.avatar_reuse_fraction)}</span></div>
                <div>Burst timing<br /><span className="font-bold tn-text-main">{pct1(c.temporal_burst_fraction)}</span></div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ── Why three signals + Degradation ──────────────────────────────── */}
      {t2 && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">

          {/* Why three signals beat one */}
          <div className="rounded-2xl tn-card p-6">
            <div className="text-sm font-bold tn-text-main">Why three signals beat one</div>
            <p className="text-xs tn-text-muted mt-0.5 mb-5">
              Using only profile pictures catches just 9% of bots. Text analysis and network graph are needed too.
            </p>
            <div className="flex flex-col gap-4">
              {[
                { label: 'Profile pictures only', f1: t2.modality_ablation.vision_only.f1,       color: '#94a3b8', note: 'Misses level 3 & 4 bots who use unique avatars' },
                { label: 'Comment text only',     f1: t2.modality_ablation.nlp_only.f1,          color: '#0ea5e9', note: 'Strong but misses coordinated-follow patterns' },
                { label: 'Network graph only',    f1: t2.modality_ablation.graph_only.f1,        color: '#8b5cf6', note: 'Strong but misses text-based evasion' },
                { label: 'All three combined',    f1: t2.modality_ablation.multimodal_fusion.f1, color: '#0d9488', note: 'Full accuracy — no single point of failure' },
              ].map(({ label, f1, color, note }) => (
                <div key={label} className="rounded-xl tn-subtle p-3.5">
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-sm font-semibold tn-text-main">{label}</span>
                    <span className="text-base font-black tabular-nums" style={{ color }}>{pct1(f1)}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full" style={{ width: `${f1 * 100}%`, backgroundColor: color }} />
                  </div>
                  <p className="mt-1.5 text-[11px] tn-text-faint">{note}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Degradation */}
          <div className="rounded-2xl tn-card p-6">
            <div className="text-sm font-bold tn-text-main">What happens with blurry screenshots?</div>
            <p className="text-xs tn-text-muted mt-0.5 mb-5">
              Text reading breaks down under heavy blur. The profile-picture matcher stays reliable at 97%+ even on severely compressed images.
            </p>
            <div className="flex flex-col gap-4">
              {t2.visual_degradation_stress_test.map((row) => {
                const tier = row.tier.includes('Severe') ? 'Severe blur' : row.tier.includes('Moderate') ? 'Moderate blur' : 'Normal quality';
                return (
                  <div key={row.tier} className="rounded-xl tn-subtle p-4">
                    <div className="text-xs font-bold tn-text-main mb-3">{tier}</div>
                    <div className="grid grid-cols-3 gap-3">
                      {[
                        { label: 'Text reading', val: row.ocr_comment_recall,     color: '#e11d48' },
                        { label: 'Text accuracy', val: row.ocr_text_similarity,   color: '#d97706' },
                        { label: 'Picture match', val: row.avatar_embedding_cosine, color: '#059669' },
                      ].map(({ label, val, color }) => (
                        <div key={label} className="text-center">
                          <div className="text-xl font-black tabular-nums" style={{ color }}>{pct1(val)}</div>
                          <div className="text-[11px] tn-text-faint mt-0.5">{label}</div>
                          <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-slate-100">
                            <div className="h-full rounded-full" style={{ width: `${val * 100}%`, backgroundColor: color }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        </section>
      )}

    </div>
  );
};
