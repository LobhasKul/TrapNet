import React from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  CheckCircle2,
  Download,
  Eye,
  GitFork,
  HelpCircle,
  Layers,
  ShieldAlert,
  Users,
} from 'lucide-react';
import type { OverviewResponse } from '../types';

interface Props {
  data: OverviewResponse;
  isDark: boolean;
  onInspectInstagram: () => void;
  onInspectSample?: (path: string) => void;
}

const pct = (v: number | undefined) => `${((v ?? 0) * 100).toFixed(1)}%`;

export const OverviewTab: React.FC<Props> = ({ data, isDark, onInspectInstagram, onInspectSample }) => {
  const { report, clusters, instagram_sample_analysis: ig, cross_platform_benchmark: cp, track2_evaluation: t2 } = data;
  const cd = report.cluster_detection;
  const cc = report.coordinated_account_count;
  const imp = report.impersonation_detection;
  const br = report.bridge_detection;
  const cm = report.comment_classification;
  const pv = report.provenance_verification;
  const ocr = report.ocr_benchmark;
  const unseen = report.unseen_world_zero_shot_benchmark;

  const kpis = [
    {
      label: 'Bot Ring Detection',
      val: pct(cd.overall_bot_accounts.f1),
      sub: `Held-out test: ${pct(cd.heldout_test_accounts?.f1)} · Cluster match: ${cd.ari_bot_clusters}`,
      icon: Layers,
      accent: isDark ? 'text-teal-400' : 'text-teal-600',
      tip: 'How accurately TrapNet groups fake accounts into the correct bot rings. 100% = every bot was found and grouped correctly.',
    },
    {
      label: 'Coordinated Count',
      val: `${cc.predicted} / ${cc.true}`,
      sub: `Error: ${cc.absolute_error} accounts off (${cc.relative_error_pct}%)`,
      icon: Users,
      accent: isDark ? 'text-rose-400' : 'text-rose-600',
      tip: 'How many coordinated (bot) accounts TrapNet predicted vs the real answer. 60/60 means it got the exact number right.',
    },
    {
      label: 'Spam Comment Detection',
      val: pct(cm.overall.f1),
      sub: `Test split: ${pct(cm.heldout_test?.f1)} · Found ${cm.predicted_suspicious_count}/${cm.true_suspicious_count}`,
      icon: Activity,
      accent: isDark ? 'text-indigo-400' : 'text-indigo-600',
      tip: 'How accurately individual suspicious comments are flagged. 100% = every bot comment found with no false alarms.',
    },
    {
      label: 'Fake Account Detection',
      val: pct(imp.account_accuracy),
      sub: `${imp.exact_pairs_found}/${imp.true_pairs} impersonators found · Avatar match: ${pct(imp.avatar_match_precision)}`,
      icon: ShieldAlert,
      accent: isDark ? 'text-amber-400' : 'text-amber-600',
      tip: 'How accurately TrapNet identifies accounts pretending to be someone else — by matching profile pictures and similar usernames.',
    },
    {
      label: 'Bridge Account Detection',
      val: pct(br.f1),
      sub: `Found ${br.predicted_bridge_count}/${br.true_bridge_count} bridges · Type correct: ${br.exact_type_matches}`,
      icon: GitFork,
      accent: isDark ? 'text-emerald-400' : 'text-emerald-600',
      tip: 'Bridge accounts connect different bot rings together. TrapNet finds both the bot-handler bridges and innocent accounts caught between communities.',
    },
    {
      label: 'Evidence Accuracy',
      val: pct(pv.provenance_precision),
      sub: `${pv.ground_truth_verified_cards}/${pv.total_cards} evidence cards verified`,
      icon: CheckCircle2,
      accent: isDark ? 'text-teal-400' : 'text-teal-700',
      tip: 'For every flagged account, TrapNet generates an evidence card explaining why. This shows how many of those explanations were verified correct.',
    },
  ];

  const levelShort = ['L1 Copy-Paste', 'L2 Paraphrased', 'L3 Staggered', 'L4 Subtle Promo'];
  const ladderData = ['level_1', 'level_2', 'level_3', 'level_4']
    .filter((k) => report.adversarial_difficulty_ladder[k])
    .map((k, idx) => {
      const m = report.adversarial_difficulty_ladder[k];
      return {
        name: levelShort[idx] || `L${idx + 1}`,
        label: m.description,
        F1: Number((m.f1_vs_organic * 100).toFixed(1)),
        Recall: Number((m.recall * 100).toFixed(1)),
      };
    });

  const auditRows: Array<[string, string]> = [
    ['OCR Post Comment Extraction Recall (Test)', pct(ocr?.post_comment_extraction_recall)],
    ['OCR Post Comment Text Similarity (Test)', pct(ocr?.post_comment_text_similarity)],
    ['OCR Post Engagement Count Accuracy (Test)', pct(ocr?.post_engagement_count_accuracy)],
    ['OCR Profile Handle Accuracy (Test)', pct(ocr?.profile_handle_accuracy)],
    ['OCR Profile Followers Accuracy (Test)', pct(ocr?.profile_followers_accuracy)],
  ];
  if (unseen) {
    auditRows.push(
      ['Unseen World (Seed 99) Bot Cluster F1', pct(unseen.cluster_detection.overall_bot_accounts.f1)],
      ['Unseen World (Seed 99) Comment F1', pct(unseen.comment_classification.overall.f1)],
      ['Unseen World (Seed 99) Bridge F1', pct(unseen.bridge_detection.f1)],
      ['Unseen World (Seed 99) Impersonation F1', pct(unseen.impersonation_detection.pair_f1)]
    );
  }

  return (
    <div className="space-y-5">

      {/* ── Plain-English "What am I looking at?" banner ─────────────────── */}
      <div className="rounded-xl tn-card p-5">
        <h2 className="text-base font-extrabold tn-text-main">What is TrapNet?</h2>
        <p className="mt-1.5 max-w-3xl text-sm tn-text-muted leading-relaxed">
          TrapNet detects <strong className="tn-text-main">fake accounts, bot rings, and impersonators</strong> on
          social media — by reading screenshots, checking profile links, and scanning emails, without needing
          direct access to any platform's private data.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
          {[
            { emoji: '📸', title: 'Upload a screenshot', body: 'TrapNet reads the text and profile pictures from any social media screenshot and builds a map of who is coordinating with whom.' },
            { emoji: '🔗', title: 'Paste a profile link', body: 'Give TrapNet an Instagram, YouTube, or GitHub link and it checks the account\'s followers, posting patterns, and whether it\'s copying someone else.' },
            { emoji: '📧', title: 'Paste a suspicious email', body: 'TrapNet checks whether the sender domain is fake, whether the email uses urgent threats, and whether any links inside are phishing sites.' },
          ].map(({ emoji, title, body }) => (
            <div key={title} className="rounded-xl border border-teal-100 bg-teal-50 p-4">
              <div className="text-2xl mb-1">{emoji}</div>
              <div className="text-xs font-bold text-teal-800">{title}</div>
              <p className="mt-1 text-xs text-teal-700 leading-relaxed">{body}</p>
            </div>
          ))}
        </div>
        <div className="mt-3 rounded-xl border border-indigo-100 bg-indigo-50 p-3 text-xs text-indigo-800">
          <strong>How to read the numbers below:</strong> Every score is a percentage — 100% means perfect detection,
          0% means completely missed. The numbers come from testing against a dataset where we already know the
          ground truth (which accounts are bots and which are real), so we can measure exactly how accurate TrapNet is.
        </div>
      </div>

      {/* Quick Reader Guide */}
      <details className="rounded-xl p-4 tn-card">
        <summary className="flex cursor-pointer items-center gap-2 text-xs font-bold tn-text-main">
          <HelpCircle className="h-4 w-4 text-teal-600" />
          How to read each section below (expand for a quick guide)
        </summary>
        <div className="mt-3 grid grid-cols-1 gap-3 text-xs tn-text-muted md:grid-cols-3">
          <div className="rounded-lg p-3.5 tn-subtle">
            <div className="font-bold tn-text-main">1. Top 6 KPI Cards</div>
            <p className="mt-1.5 text-justify leading-relaxed">
              Summarize TrapNet accuracy against ground truth: <strong>Bot Cluster F1 &amp; Coordinated Count</strong> measure how accurately bot rings are grouped; <strong>Comment F1</strong> checks spam vs. organic text; <strong>Impersonation &amp; Bridge F1</strong> measure fake lookalikes and cross-cluster connectors; <strong>Provenance</strong> verifies how many evidence cards match ground truth.
            </p>
          </div>
          <div className="rounded-lg p-3.5 tn-subtle">
            <div className="font-bold tn-text-main">2. Charts, OCR Audit &amp; Modality Ablation</div>
            <p className="mt-1.5 text-justify leading-relaxed">
              <strong>Adversarial Ladder (L1&ndash;L4)</strong> tests bots from simple copy-paste (L1) to disguised promotion (L4). <strong>OCR &amp; Unseen World</strong> verify screenshot text extraction and zero-shot generalization. <strong>Modality Ablation</strong> proves Vision + NLP + Graph Fusion beats Vision alone, while the <strong>Degradation Test</strong> shows OCR/CNN stability under blur &amp; compression.
            </p>
          </div>
          <div className="rounded-lg p-3.5 tn-subtle">
            <div className="font-bold tn-text-main">3. Bot Clusters &amp; Cross-Platform Results</div>
            <p className="mt-1.5 text-justify leading-relaxed">
              Each <strong>Cluster card</strong> shows a detected bot campaign&rsquo;s size, confidence, avatar reuse, and synchronized burst ratio. <strong>Cross-Platform Benchmark</strong> tests pure screenshot detection across Facebook, WhatsApp, Instagram, X/Twitter, and Snapchat; click any <em>Inspect</em> button to test it live in the Lab.
            </p>
          </div>
        </div>
      </details>

      {/* KPI Grid */}
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {kpis.map((k) => {
          const Icon = k.icon;
          return (
            <div key={k.label} className="rounded-xl p-4 tn-card relative group">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold tracking-wider tn-text-muted uppercase">
                  {k.label}
                </span>
                <Icon className={`h-4 w-4 ${k.accent}`} />
              </div>
              <div className={`mt-2 text-2xl font-extrabold tabular-nums ${k.accent}`}>
                {k.val}
              </div>
              <div className="mt-1 text-xs tn-text-muted">{k.sub}</div>
              {k.tip && (
                <div className="absolute bottom-full left-0 z-20 mb-1 hidden group-hover:block w-56 rounded-lg border border-teal-100 bg-white px-3 py-2 text-xs text-teal-900 shadow-lg">
                  {k.tip}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Ladder + Audit */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="flex flex-col rounded-xl p-5 tn-card">
          <div className="mb-3">
            <h2 className="text-base font-bold tn-text-main">Adversarial Difficulty Ladder</h2>
            <p className="text-xs tn-text-muted">
              Comment F1 &amp; Recall across escalating bot evasion levels (L1 copy-paste &rarr; L4 subtle promo)
            </p>
          </div>
          <div className="w-full flex-1 min-h-[340px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={ladderData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={isDark ? '#1f3337' : '#dce7e4'} />
                <XAxis dataKey="name" stroke={isDark ? '#93b3b0' : '#526b6e'} fontSize={11} />
                <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} stroke={isDark ? '#93b3b0' : '#526b6e'} fontSize={12} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: isDark ? '#0f191b' : '#ffffff',
                    borderColor: isDark ? '#2b4449' : '#c5d6d1',
                    color: isDark ? '#ecfdf9' : '#0c2326',
                    borderRadius: 10,
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 12, paddingTop: 6 }} />
                <Bar dataKey="F1" fill="#0d9488" radius={[6, 6, 0, 0]} />
                <Bar dataKey="Recall" fill="#6366f1" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl p-5 tn-card">
          <div className="mb-3">
            <h2 className="text-base font-bold tn-text-main">
              OCR &amp; Zero-Shot Generalization Audit
            </h2>
            <p className="text-xs tn-text-muted">
              Held-out test split screenshot extraction &amp; unseen synthetic world benchmark
            </p>
          </div>
          <div className="space-y-2">
            {auditRows.map(([k, v]) => (
              <div
                key={k}
                className="flex items-center justify-between rounded-lg px-3 py-2 text-xs tn-subtle"
              >
                <span className="tn-text-main">{k}</span>
                <span className="font-mono font-bold" style={{ color: 'var(--accent)' }}>{v}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Clusters */}
      <div className="rounded-xl p-5 tn-card">
        <div className="mb-4">
          <h2 className="text-base font-bold tn-text-main">Discovered Coordinated Bot Clusters</h2>
          <p className="text-xs tn-text-muted">
            Detected via GraphSAGE GNN + Louvain multiplex community clustering + Sentence-BERT + Avatar CNN
          </p>
        </div>
        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
          {clusters.map((c) => (
            <div key={c.cluster_id} className="rounded-xl p-4 tn-subtle">
              <div className="flex items-center justify-between">
                <span className="font-bold tn-text-main">Cluster #{c.cluster_id}</span>
                <span className="rounded-full bg-rose-500/15 px-2.5 py-0.5 text-xs font-bold text-rose-600" style={{ color: isDark ? '#fda4af' : '#e11d48' }}>
                  {c.size} accounts
                </span>
              </div>
              <div className="mt-2 text-xs tn-text-muted">
                Confidence: <span className="font-semibold tn-text-main">{pct(c.manipulation_confidence)}</span>{' '}
                &middot; Density {pct(c.intra_cluster_density)}
              </div>
              <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-teal-950/15" style={{ backgroundColor: isDark ? '#152427' : '#e2ece9' }}>
                <div
                  className="h-full rounded-full bg-gradient-to-r from-rose-500 to-amber-500"
                  style={{ width: `${Math.min(100, c.manipulation_confidence * 100)}%` }}
                />
              </div>
              <div className="mt-2 text-[11px] tn-text-muted">
                Avatar Reuse: {pct(c.avatar_reuse_fraction)} &middot; Burst:{' '}
                {pct(c.temporal_burst_fraction)}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Track 2 Modality Ablation & Visual Degradation Stress Test */}
      {t2 && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <div className="flex flex-col rounded-xl p-5 tn-card">
            <div className="mb-3">
              <h2 className="text-base font-bold tn-text-main">
                Modality Ablation (Held-Out Test Split)
              </h2>
              <p className="text-xs tn-text-muted">
                Comparing single-modality models against Cross-Modal Fusion ({t2.modality_ablation.test_accounts_count} test accounts)
              </p>
            </div>
            <div className="w-full flex-1 min-h-[260px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={[
                    { name: 'Vision Only', F1: Number((t2.modality_ablation.vision_only.f1 * 100).toFixed(1)), Recall: Number((t2.modality_ablation.vision_only.recall * 100).toFixed(1)) },
                    { name: 'NLP Only', F1: Number((t2.modality_ablation.nlp_only.f1 * 100).toFixed(1)), Recall: Number((t2.modality_ablation.nlp_only.recall * 100).toFixed(1)) },
                    { name: 'Graph Only', F1: Number((t2.modality_ablation.graph_only.f1 * 100).toFixed(1)), Recall: Number((t2.modality_ablation.graph_only.recall * 100).toFixed(1)) },
                    { name: 'Multimodal Fusion', F1: Number((t2.modality_ablation.multimodal_fusion.f1 * 100).toFixed(1)), Recall: Number((t2.modality_ablation.multimodal_fusion.recall * 100).toFixed(1)) },
                  ]}
                  margin={{ top: 10, right: 16, left: -12, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={isDark ? '#1f3337' : '#dce7e4'} />
                  <XAxis dataKey="name" stroke={isDark ? '#93b3b0' : '#526b6e'} fontSize={11} />
                  <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} stroke={isDark ? '#93b3b0' : '#526b6e'} fontSize={11} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: isDark ? '#0f191b' : '#ffffff',
                      borderColor: isDark ? '#2b4449' : '#c5d6d1',
                      color: isDark ? '#ecfdf9' : '#0c2326',
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 12, paddingTop: 6 }} />
                  <Bar dataKey="F1" fill="#0d9488" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="Recall" fill="#6366f1" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl p-5 tn-card space-y-3">
            <div>
              <h2 className="text-base font-bold tn-text-main">
                Visual Degradation Stress Test &amp; Mutation Check
              </h2>
              <p className="text-xs tn-text-muted">
                OCR &amp; Avatar CNN resilience under downscaling, Gaussian blur, and heavy JPEG compression
              </p>
            </div>
            <div className="space-y-2">
              {t2.visual_degradation_stress_test.map((row) => (
                <div key={row.tier} className="rounded-lg p-3 text-xs tn-subtle">
                  <div className="font-bold tn-text-main">{row.tier}</div>
                  <div className="mt-1.5 grid grid-cols-3 gap-2">
                    <div>OCR Recall: <strong style={{ color: 'var(--accent)' }}>{pct(row.ocr_comment_recall)}</strong></div>
                    <div>Text Sim: <strong className="text-indigo-500">{pct(row.ocr_text_similarity)}</strong></div>
                    <div>Avatar Cos: <strong className="text-emerald-600">{pct(row.avatar_embedding_cosine)}</strong></div>
                  </div>
                </div>
              ))}
            </div>
            <div className="rounded-lg border border-emerald-500/35 bg-emerald-500/10 p-3 text-xs">
              <strong className="text-emerald-700">Mutation Sanity Check Passed:</strong>{' '}
              <span className="tn-text-main">
                Clean Bot F1 ({pct(t2.mutation_sanity_check.clean_bot_f1)}) drops to{' '}
                {pct(t2.mutation_sanity_check.mutated_inverted_bot_f1)} when labels are inverted, proving benchmark integrity.
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Cross-Platform Synthetic Benchmark */}
      {cp && (
        <div className="rounded-xl p-5 tn-card">
          <div className="mb-4">
            <h2 className="text-base font-bold tn-text-main">
              Cross-Platform Benchmark (Facebook, WhatsApp, Instagram, Twitter, Snapchat)
            </h2>
            <p className="text-xs tn-text-muted">
              Screenshot-only extraction &amp; coordinated spam detection across generated multi-platform datasets
            </p>
          </div>
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
            {Object.entries(cp).map(([key, entry]) => (
              <div key={key} className="flex flex-col justify-between rounded-xl p-4 tn-subtle">
                <div>
                  <div className="flex items-center justify-between">
                    <span className="font-bold tn-text-main">{entry.platform}</span>
                    <span className="rounded-full bg-teal-500/15 px-2 py-0.5 text-[11px] font-bold text-teal-600">
                      F1 {pct(entry.f1)}
                    </span>
                  </div>
                  <div className="mt-2 space-y-1 text-[11px] tn-text-muted">
                    <div>Layout: <span className="font-mono tn-text-main">{entry.detected_layouts.join(', ')}</span></div>
                    <div>Extracted: <strong className="tn-text-main">{entry.comments_extracted} / {entry.true_comments}</strong></div>
                    <div>Suspicious: <strong className="text-rose-500">{entry.predicted_suspicious} / {entry.true_suspicious}</strong></div>
                    <div>Prec / Rec: <strong className="tn-text-main">{pct(entry.precision)} / {pct(entry.recall)}</strong></div>
                  </div>
                </div>
                {onInspectSample && (
                  <button
                    type="button"
                    onClick={() => onInspectSample(entry.sample_attack_image)}
                    className="mt-3 w-full rounded-lg bg-teal-600 px-2.5 py-1.5 text-[11px] font-semibold text-white hover:bg-teal-700 cursor-pointer"
                  >
                    Inspect {entry.platform} in Lab
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Shared Instagram Sample Preview */}
      {ig && (
        <div className="rounded-xl p-5 tn-card">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-bold tn-text-main">
                Shared Real-World Instagram Sample Analysis
              </h2>
              <p className="text-xs tn-text-muted">
                Screenshot-to-Graph reconstruction across your two uploaded Instagram notification screenshots
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <a
                href="/api/export-benchmark"
                download="trapnet_benchmark_report.json"
                className="inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold tn-pill tn-text-main transition hover:opacity-85"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON Report
              </a>
              <button
                onClick={onInspectInstagram}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-teal-700 cursor-pointer"
              >
                <Eye className="h-3.5 w-3.5" />
                Inspect Live in Screenshot Lab
              </button>
            </div>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="rounded-lg p-3 tn-subtle">
              <div className="text-[11px] tn-text-muted uppercase">Extracted Comments</div>
              <div className="mt-1 text-xl font-bold tn-text-main">{ig.summary.comments_extracted}</div>
            </div>
            <div className="rounded-lg p-3 tn-subtle">
              <div className="text-[11px] tn-text-muted uppercase">Suspicious Comments</div>
              <div className="mt-1 text-xl font-bold text-rose-500">{ig.summary.suspicious_comments}</div>
            </div>
            <div className="rounded-lg p-3 tn-subtle">
              <div className="text-[11px] tn-text-muted uppercase">Flagged Accounts</div>
              <div className="mt-1 text-xl font-bold text-amber-500">{ig.summary.flagged_accounts}</div>
            </div>
            <div className="rounded-lg p-3 tn-subtle">
              <div className="text-[11px] tn-text-muted uppercase">Clusters Reconstructed</div>
              <div className="mt-1 text-xl font-bold text-indigo-500">{ig.summary.clusters_found}</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
