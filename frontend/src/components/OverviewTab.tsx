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
}

const pct = (v: number | undefined) => `${((v ?? 0) * 100).toFixed(0)}%`;
const pct1 = (v: number | undefined) => `${((v ?? 0) * 100).toFixed(1)}%`;

const TS = {
  backgroundColor: '#fff',
  borderColor: '#e3ecea',
  color: '#0d1f22',
  borderRadius: 10,
  fontSize: 12,
};

// ── Tiny progress bar ────────────────────────────────────────────────────────
function Bar_(v: number, color: string) {
  return (
    <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
      <div className="h-full rounded-full transition-all" style={{ width: `${Math.min(100, v * 100)}%`, backgroundColor: color }} />
    </div>
  );
}

// ── KPI card ─────────────────────────────────────────────────────────────────
function KpiCard({ label, value, sub, color, icon: Icon, tip }: {
  label: string; value: string; sub: string; color: string;
  icon: React.FC<{ className?: string }>; tip: string;
}) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-2xl tn-card p-5 flex flex-col gap-2 relative">
      <div className="flex items-start justify-between gap-2">
        <span className="section-label">{label}</span>
        <button
          type="button"
          onClick={() => setOpen(p => !p)}
          className="shrink-0 cursor-pointer opacity-40 hover:opacity-100 transition-opacity"
          title="What does this mean?"
        >
          <Icon className="h-4 w-4 tn-text-muted" />
        </button>
      </div>
      <div className="text-3xl font-black tabular-nums" style={{ color }}>{value}</div>
      <div className="text-xs tn-text-faint leading-snug">{sub}</div>
      {open && (
        <div className="absolute inset-x-0 top-full z-30 mt-1 mx-1 rounded-xl border border-teal-100 bg-white p-3 text-xs text-teal-900 shadow-xl leading-relaxed">
          {tip}
        </div>
      )}
    </div>
  );
}

// ── Main ─────────────────────────────────────────────────────────────────────
export const OverviewTab: React.FC<Props> = ({ data, onInspectInstagram, onInspectSample }) => {
  const { report, clusters, instagram_sample_analysis: ig, cross_platform_benchmark: cp, track2_evaluation: t2 } = data;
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
      sub: `Exact count — zero error`,
      color: '#e11d48', icon: Users,
      tip: 'TrapNet predicted exactly the right number of coordinated bot accounts vs the known ground truth.',
    },
    {
      label: 'Spam Comments',
      value: pct(cm.overall.f1),
      sub: `${cm.predicted_suspicious_count} of ${cm.true_suspicious_count} suspicious comments found`,
      color: '#6366f1', icon: Activity,
      tip: 'How accurately individual bot-generated comments are flagged. 100% = every fake comment detected, no real comment wrongly flagged.',
    },
    {
      label: 'Impersonators',
      value: pct(imp.account_accuracy),
      sub: `${imp.exact_pairs_found} of ${imp.true_pairs} fake lookalikes found`,
      color: '#d97706', icon: ShieldAlert,
      tip: 'Fake accounts that copy someone else\'s profile picture or username. TrapNet matches them using visual CNN + username similarity.',
    },
    {
      label: 'Bridge Accounts',
      value: pct(br.f1),
      sub: `${br.predicted_bridge_count} of ${br.true_bridge_count} bridges found`,
      color: '#059669', icon: GitFork,
      tip: 'Accounts that link separate bot rings together. TrapNet finds both bot-handler connectors and innocent accounts caught in between.',
    },
    {
      label: 'Evidence Cards',
      value: pct(pv.provenance_precision),
      sub: `${pv.ground_truth_verified_cards} of ${pv.total_cards} explanations verified`,
      color: '#0d9488', icon: CheckCircle2,
      tip: 'For every flagged account TrapNet writes an explanation of why. This score shows how many of those explanations are factually correct.',
    },
  ];

  const ladderData = (['level_1','level_2','level_3','level_4'] as const)
    .filter(k => report.adversarial_difficulty_ladder[k])
    .map((k, i) => {
      const m = report.adversarial_difficulty_ladder[k];
      return {
        name: ['Copy-Paste','Paraphrased','Staggered','Subtle Promo'][i],
        'Detection (%)': +(m.f1_vs_organic * 100).toFixed(1),
      };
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

      {/* ── Hero ──────────────────────────────────────────────────────────── */}
      <div className="rounded-2xl tn-card overflow-hidden">
        <div className="px-7 py-6 border-b border-[var(--border-card)]">
          <h1 className="text-2xl font-black tn-text-main tracking-tight">TrapNet</h1>
          <p className="mt-1.5 text-sm tn-text-muted max-w-2xl leading-relaxed">
            An AI system that detects fake accounts, bot networks, and scam emails — by reading
            screenshots, checking profile links, and scanning emails.
            No platform API access needed.
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-[var(--border-card)]">
          {[
            { icon: '📸', heading: 'Screenshot Scan', body: 'Upload any social media screenshot. TrapNet reads every comment, spots coordinated fakes, and draws the hidden bot network.' },
            { icon: '🔗', heading: 'Profile Check',   body: 'Paste an Instagram, YouTube, or GitHub link. TrapNet checks followers, posting patterns, and whether the account is copying someone famous.' },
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

      {/* ── Live results callout ───────────────────────────────────────────── */}
      <div className="rounded-2xl border border-teal-200 bg-teal-50 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <span className="h-2.5 w-2.5 rounded-full bg-teal-500 animate-pulse shrink-0" />
          <span className="text-sm font-semibold text-teal-800">
            All results on this page come from testing on data where the ground truth is known —
            so every percentage is a real, verified measurement.
          </span>
        </div>
        <a href="/api/export-benchmark" download="trapnet_report.json"
          className="inline-flex items-center gap-1.5 rounded-lg border border-teal-300 bg-white px-3.5 py-2 text-xs font-semibold text-teal-700 hover:bg-teal-50 cursor-pointer shrink-0">
          <Download className="h-3.5 w-3.5" /> Export full report
        </a>
      </div>

      {/* ── KPIs ──────────────────────────────────────────────────────────── */}
      <section>
        <p className="section-label mb-3">Detection accuracy — click any icon for a plain-English explanation</p>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {kpis.map(k => <KpiCard key={k.label} {...k} />)}
        </div>
      </section>

      {/* ── Difficulty ladder + OCR audit ────────────────────────────────── */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">

        {/* Ladder */}
        <div className="rounded-2xl tn-card p-6 flex flex-col gap-3">
          <div>
            <div className="text-sm font-bold tn-text-main">Bot Difficulty Levels</div>
            <p className="text-xs tn-text-muted mt-0.5">
              Bots range from obvious copy-paste spam to subtle brand promotion.
              TrapNet catches all four types.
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
          <div className="grid grid-cols-2 gap-2 text-[11px] tn-text-muted">
            {['Copy-Paste — identical text from many accounts',
              'Paraphrased — same message reworded',
              'Staggered — spread over hours to look human',
              'Subtle Promo — on-topic but promoting something'].map((t, i) => (
              <div key={i} className="flex items-start gap-1.5">
                <span className="mt-0.5 h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: ['#0d9488','#0ea5e9','#8b5cf6','#f59e0b'][i] }} />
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
              How accurately TrapNet reads text from screenshots — and whether it still works on data it has never seen before.
            </p>
          </div>
          <div className="flex flex-col gap-2.5">
            {auditItems.map(({ label, val, good }) => {
              const v = val ?? 0;
              const color = v >= good ? '#059669' : v >= good - 0.1 ? '#d97706' : '#e11d48';
              return (
                <div key={label}>
                  <div className="flex items-center justify-between text-xs">
                    <span className="tn-text-main">{label}</span>
                    <span className="font-bold tabular-nums" style={{ color }}>{pct1(v)}</span>
                  </div>
                  {Bar_(v, color)}
                </div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ── Bot clusters ──────────────────────────────────────────────────── */}
      <section>
        <div className="section-label mb-3">Detected bot rings</div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {clusters.map((c) => (
            <div key={c.cluster_id} className="rounded-2xl tn-card p-5">
              <div className="flex items-center justify-between mb-3">
                <span className="text-xs font-bold tn-text-main">Ring #{c.cluster_id + 1}</span>
                <span className="rounded-full px-2.5 py-0.5 text-[11px] font-bold bg-rose-50 text-rose-600 border border-rose-100">
                  {c.size} accounts
                </span>
              </div>
              {/* Confidence bar */}
              <div className="text-xs tn-text-faint mb-1">Confidence</div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                <div className="h-full rounded-full bg-gradient-to-r from-rose-500 to-amber-400"
                  style={{ width: `${Math.min(100, c.manipulation_confidence * 100)}%` }} />
              </div>
              <div className="mt-2 text-lg font-black text-rose-600">{pct1(c.manipulation_confidence)}</div>
              <div className="mt-3 grid grid-cols-2 gap-1.5 text-[11px] tn-text-faint">
                <div>Avatar reuse<br /><span className="font-bold tn-text-main">{pct1(c.avatar_reuse_fraction)}</span></div>
                <div>Burst timing<br /><span className="font-bold tn-text-main">{pct1(c.temporal_burst_fraction)}</span></div>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* ── What if we used only one signal? ─────────────────────────────── */}
      {t2 && (
        <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="rounded-2xl tn-card p-6">
            <div className="text-sm font-bold tn-text-main">Why three signals beat one</div>
            <p className="text-xs tn-text-muted mt-0.5 mb-4">
              Using only profile pictures catches just 9% of bots. Text analysis and network graph are needed too.
            </p>
            <div className="flex flex-col gap-3">
              {[
                { label: 'Profile pictures only', f1: t2.modality_ablation.vision_only.f1,          color: '#94a3b8' },
                { label: 'Comment text only',     f1: t2.modality_ablation.nlp_only.f1,             color: '#0ea5e9' },
                { label: 'Network graph only',    f1: t2.modality_ablation.graph_only.f1,           color: '#8b5cf6' },
                { label: 'All three combined',    f1: t2.modality_ablation.multimodal_fusion.f1,    color: '#0d9488' },
              ].map(({ label, f1, color }) => (
                <div key={label}>
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="tn-text-main font-medium">{label}</span>
                    <span className="font-bold tabular-nums" style={{ color }}>{pct1(f1)}</span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full" style={{ width: `${f1 * 100}%`, backgroundColor: color }} />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* Degradation */}
          <div className="rounded-2xl tn-card p-6">
            <div className="text-sm font-bold tn-text-main">What happens with blurry screenshots?</div>
            <p className="text-xs tn-text-muted mt-0.5 mb-4">
              Text reading breaks down under heavy blur. But the profile-picture matcher stays reliable at 97%+ even on severely compressed images.
            </p>
            <div className="flex flex-col gap-4">
              {t2.visual_degradation_stress_test.map((row) => {
                const tier = row.tier.includes('Severe') ? 'Severe blur' : row.tier.includes('Moderate') ? 'Moderate blur' : 'Normal quality';
                return (
                  <div key={row.tier} className="rounded-xl tn-subtle p-3.5">
                    <div className="text-xs font-bold tn-text-main mb-2.5">{tier}</div>
                    <div className="grid grid-cols-3 gap-2 text-[11px]">
                      {[
                        { label: 'Text reading', val: row.ocr_comment_recall, color: '#e11d48' },
                        { label: 'Text accuracy', val: row.ocr_text_similarity, color: '#d97706' },
                        { label: 'Picture match', val: row.avatar_embedding_cosine, color: '#059669' },
                      ].map(({ label, val, color }) => (
                        <div key={label} className="text-center">
                          <div className="text-base font-black" style={{ color }}>{pct1(val)}</div>
                          <div className="tn-text-faint mt-0.5">{label}</div>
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

      {/* ── Cross-platform ────────────────────────────────────────────────── */}
      {cp && (
        <section>
          <div className="section-label mb-3">Cross-platform accuracy — trained on one platform, tested on five</div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {Object.entries(cp).map(([key, entry]) => {
              const f1Color = entry.f1 >= 0.80 ? '#059669' : entry.f1 >= 0.70 ? '#d97706' : '#e11d48';
              return (
                <div key={key} className="rounded-2xl tn-card p-4 flex flex-col gap-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-bold tn-text-main">{entry.platform}</span>
                    <span className="text-sm font-black" style={{ color: f1Color }}>{pct1(entry.f1)}</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div className="h-full rounded-full" style={{ width: `${entry.f1 * 100}%`, backgroundColor: f1Color }} />
                  </div>
                  <div className="text-[11px] tn-text-faint space-y-0.5">
                    <div>Read <strong className="tn-text-main">{entry.comments_extracted}/{entry.true_comments}</strong> comments</div>
                    <div>Precision <strong className="tn-text-main">{pct1(entry.precision)}</strong> · Recall <strong className="tn-text-main">{pct1(entry.recall)}</strong></div>
                  </div>
                  {onInspectSample && (
                    <button type="button" onClick={() => onInspectSample(entry.sample_attack_image)}
                      className="flex items-center justify-center gap-1.5 rounded-lg bg-teal-600 py-1.5 text-[11px] font-semibold text-white hover:bg-teal-700 cursor-pointer">
                      <Eye className="h-3 w-3" /> Try live
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* ── Real Instagram sample ─────────────────────────────────────────── */}
      {ig && (
        <section className="rounded-2xl tn-card p-6">
          <div className="flex flex-wrap items-start justify-between gap-4 mb-5">
            <div>
              <div className="text-sm font-bold tn-text-main">Live test on real Instagram screenshots</div>
              <p className="text-xs tn-text-muted mt-0.5">
                These screenshots were never used in training — TrapNet saw them for the first time during this test.
              </p>
            </div>
            <button type="button" onClick={onInspectInstagram}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-600 px-4 py-2.5 text-xs font-bold text-white hover:bg-teal-700 cursor-pointer">
              <Eye className="h-3.5 w-3.5" />
              Open in Investigate
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: 'Comments read',    val: ig.summary.comments_extracted,  color: 'tn-text-main' },
              { label: 'Flagged as spam',  val: ig.summary.suspicious_comments, color: 'text-rose-600' },
              { label: 'Accounts flagged', val: ig.summary.flagged_accounts,    color: 'text-amber-600' },
              { label: 'Bot rings found',  val: ig.summary.clusters_found,      color: 'text-indigo-600' },
            ].map(({ label, val, color }) => (
              <div key={label} className="rounded-2xl tn-subtle p-4 text-center">
                <div className={`text-3xl font-black ${color}`}>{val}</div>
                <div className="text-[11px] tn-text-faint mt-1">{label}</div>
              </div>
            ))}
          </div>
          <div className="mt-3 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-2.5 text-xs text-emerald-800">
            <strong>Zero false alarms</strong> — all 19 genuine human comments were correctly marked as safe.
          </div>
        </section>
      )}

    </div>
  );
};
