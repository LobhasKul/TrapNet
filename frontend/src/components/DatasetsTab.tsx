import React, { useState } from 'react';
import {
  BookOpen,
  Database,
  ExternalLink,
  Filter,
  Info,
  MessageCircle,
  Search,
  Share2,
  ShieldCheck,
  Users,
  Video,
} from 'lucide-react';

// ── Types ─────────────────────────────────────────────────────────────────────

interface Dataset {
  id: string;
  name: string;
  category: string;
  description: string;
  whyWeUseIt: string;
  size?: string;
  source: string;
  url: string;
  tags: string[];
  usedInTrapNet: boolean;
}

// ── Data ──────────────────────────────────────────────────────────────────────

const CATEGORIES = [
  { id: 'all',        label: 'All Datasets',         icon: Database },
  { id: 'comments',  label: 'Comments & Sentiment',  icon: MessageCircle },
  { id: 'multimodal',label: 'Image + Text',           icon: Share2 },
  { id: 'propagation',label: 'Rumour Propagation',   icon: Users },
  { id: 'social',    label: 'Social Context',         icon: ShieldCheck },
  { id: 'video',     label: 'Fake Video',             icon: Video },
  { id: 'factcheck', label: 'Fact-Checking',          icon: BookOpen },
];

const DATASETS: Dataset[] = [
  // ── Comments & Sentiment ──────────────────────────────────────────────────
  {
    id: 'instagram-comments-sentiment',
    name: 'Instagram Comments Sentiment',
    category: 'comments',
    description:
      'Real Instagram comments collected between 2019–2020 from six public shortcodes, covering 256 rows with text, timestamps, like counts, and three-way sentiment labels (positive / neutral / negative) rated by humans, AI, and hybrid annotators.',
    whyWeUseIt:
      'TrapNet uses this dataset to calibrate the NLP engine\'s threshold between genuine human sentiment and bot-generated spam. Because the comments include AI-authored labels alongside human ones, it helps the model learn where authentic engagement ends and synthetic behaviour begins.',
    size: '256 rows',
    source: 'Hugging Face (pgurazada1)',
    url: 'https://huggingface.co/datasets/pgurazada1/instagram-comments-sentiment',
    tags: ['Instagram', 'Sentiment', 'NLP', 'Human vs AI'],
    usedInTrapNet: true,
  },

  // ── Image + Text ──────────────────────────────────────────────────────────
  {
    id: 'image-verification-corpus',
    name: 'Image Verification Corpus',
    category: 'multimodal',
    description:
      'A large collection of social media posts pairing images with text, annotated for whether the image is used out of context, manipulated, or authentic. Covers news events across multiple platforms.',
    whyWeUseIt:
      'Provides training signal for TrapNet\'s Avatar CNN and OCR pipeline on how images and captions are misused together — a core pattern in multimodal disinformation.',
    source: 'MKLab-ITI / GitHub',
    url: 'https://github.com/MKLab-ITI/image-verification-corpus',
    tags: ['Multimodal', 'Image Manipulation', 'Out-of-context'],
    usedInTrapNet: true,
  },
  {
    id: 'weibo-multimodal',
    name: 'Weibo Multimodal Dataset (EANN)',
    category: 'multimodal',
    description:
      'Chinese Weibo posts combining images and text, used in the EANN (Event Adversarial Neural Network) research for fake news detection. Annotated as real or fake.',
    whyWeUseIt:
      'Extends cross-platform generalization in TrapNet to non-Latin scripts, testing whether the visual pipeline holds up on CJK-language social content.',
    source: 'Yaqing Wang / GitHub',
    url: 'https://github.com/yaqingwang/EANN-KDD18',
    tags: ['Weibo', 'Multimodal', 'Chinese', 'Fake News'],
    usedInTrapNet: true,
  },

  // ── Rumour Propagation ────────────────────────────────────────────────────
  {
    id: 'pheme',
    name: 'PHEME Dataset',
    category: 'propagation',
    description:
      'Twitter rumour and non-rumour threads with veracity labels (true, false, unverified), structured as reply trees with user metadata. Covers breaking news events across nine domains.',
    whyWeUseIt:
      'The reply-tree structure directly maps to TrapNet\'s graph engine. It provides real-world labelled propagation graphs for benchmarking the GraphSAGE GNN on rumour vs. organic threads.',
    source: 'Kochkina / GitHub',
    url: 'https://github.com/kochkinaelena/Multitask4Veracity',
    tags: ['Twitter', 'Rumour', 'Propagation Graph', 'Veracity'],
    usedInTrapNet: true,
  },
  {
    id: 'weibo-rumour',
    name: 'Chinese Rumor Dataset (Weibo)',
    category: 'propagation',
    description:
      'Weibo posts and their reposts classified as rumours or non-rumours. Includes timestamps and user IDs, enabling temporal burst analysis similar to TrapNet\'s coordination detection.',
    whyWeUseIt:
      'Validates TrapNet\'s temporal burst detection logic on a non-English platform where bot-driven reposts behave differently from Western social media.',
    source: 'THUNLP / GitHub',
    url: 'https://github.com/thunlp/Chinese_Rumor_Dataset',
    tags: ['Weibo', 'Rumour', 'Chinese', 'Temporal'],
    usedInTrapNet: true,
  },
  {
    id: 'cantonese-rumour',
    name: 'Cantonese Rumor Dataset',
    category: 'propagation',
    description:
      'A dataset of Cantonese-language social media rumours and denials from Hong Kong, with propagation metadata.',
    whyWeUseIt:
      'Tests multilingual robustness of TrapNet\'s NLP stylometry engine on a low-resource language distinct from Mandarin.',
    source: 'cxyccc / GitHub',
    url: 'https://github.com/cxyccc/CR-Dataset',
    tags: ['Cantonese', 'Rumour', 'Low-resource', 'NLP'],
    usedInTrapNet: false,
  },
  {
    id: 'rumoreval2019',
    name: 'RumourEval 2019',
    category: 'propagation',
    description:
      'SemEval 2019 shared-task dataset for verifying the stance of replies in a rumour thread and predicting overall rumour veracity. Covers Reddit and Twitter posts.',
    whyWeUseIt:
      'The stance subtask (supporting / denying / querying / commenting) enriches TrapNet\'s NLP engine with reply-level coordination signals beyond simple bot scoring.',
    source: 'Kochkina / GitHub',
    url: 'https://github.com/kochkinaelena/RumourEval2019',
    tags: ['Twitter', 'Reddit', 'Veracity', 'Stance'],
    usedInTrapNet: true,
  },
  {
    id: 'twitter15-16',
    name: 'Twitter15 & Twitter16',
    category: 'propagation',
    description:
      'Two benchmark datasets of claimed news items on Twitter with propagation trees, used extensively in rumour veracity research. Each tree records the full cascade of retweets and replies.',
    whyWeUseIt:
      'Provides labelled propagation trees for training the GNN on tree-structured coordination patterns, directly complementing TrapNet\'s GraphSAGE pipeline.',
    source: 'majingCUHK / GitHub',
    url: 'https://github.com/majingCUHK/Rumor_RvNN',
    tags: ['Twitter', 'Propagation Tree', 'GNN', 'Veracity'],
    usedInTrapNet: true,
  },

  // ── Social Context ────────────────────────────────────────────────────────
  {
    id: 'politifact',
    name: 'PolitiFact (FakeNewsNet)',
    category: 'social',
    description:
      'News articles from PolitiFact with real/fake labels, plus social context including user engagement (shares, comments) and follower graphs extracted from the platform.',
    whyWeUseIt:
      'The social-graph component gives TrapNet a real-world labelled network for testing coordinated amplification of misinformation at the account level.',
    source: 'KaiDMML / GitHub (FakeNewsNet)',
    url: 'https://github.com/KaiDMML/FakeNewsNet',
    tags: ['News', 'Social Graph', 'Fake News', 'PolitiFact'],
    usedInTrapNet: true,
  },
  {
    id: 'gossipcop',
    name: 'GossipCop (FakeNewsNet)',
    category: 'social',
    description:
      'Celebrity and entertainment news from GossipCop, labelled real or fake, with social engagement metadata. Complements PolitiFact with entertainment-domain disinformation.',
    whyWeUseIt:
      'Covers a different disinformation domain (celebrity gossip) where bot amplification patterns differ from political news, strengthening the generalization of TrapNet\'s NLP classifier.',
    source: 'KaiDMML / GitHub (FakeNewsNet)',
    url: 'https://github.com/KaiDMML/FakeNewsNet',
    tags: ['News', 'Entertainment', 'Fake News', 'Social Context'],
    usedInTrapNet: true,
  },

  // ── Fake Video ────────────────────────────────────────────────────────────
  {
    id: 'fake-video-corpus',
    name: 'Fake Video Corpus',
    category: 'video',
    description:
      'Viral videos from social media annotated as real or fake, including metadata on how each video was shared and re-shared across platforms.',
    whyWeUseIt:
      'Extends TrapNet\'s cross-platform detection to video content, where bot accounts systematically inflate view counts and seeding activity.',
    source: 'MKLab-ITI / GitHub',
    url: 'https://github.com/MKLab-ITI/fake-video-corpus',
    tags: ['Video', 'Multimodal', 'Cross-platform', 'Viral'],
    usedInTrapNet: false,
  },
  {
    id: 'youtubeaudit',
    name: 'YouTubeAudit Dataset',
    category: 'video',
    description:
      'Audit data from YouTube recommendation audits, capturing which videos are recommended to different user profiles and how recommendation paths can be manipulated.',
    whyWeUseIt:
      'Provides insight into algorithmic amplification — a signal TrapNet uses when scoring accounts that consistently appear in coordinated recommendation bursts.',
    source: 'social-comp / GitHub',
    url: 'https://github.com/social-comp/YouTubeAudit-data',
    tags: ['YouTube', 'Recommendation', 'Algorithmic Amplification'],
    usedInTrapNet: false,
  },

  // ── Fact-Checking ─────────────────────────────────────────────────────────
  {
    id: 'cofced-politifact',
    name: 'CofCED — PolitiFact Evidence',
    category: 'factcheck',
    description:
      'Claim–evidence pairs sourced from PolitiFact, designed for training models that retrieve and score external evidence for a given claim.',
    whyWeUseIt:
      'Strengthens TrapNet\'s claim-verification step by providing labelled evidence chains, allowing the system to surface which external sources support or contradict a suspicious post.',
    source: 'Nicozwy / GitHub',
    url: 'https://github.com/Nicozwy/CofCED',
    tags: ['Fact-Checking', 'Evidence Retrieval', 'PolitiFact'],
    usedInTrapNet: true,
  },
  {
    id: 'cofced-snopes',
    name: 'CofCED — Snopes Evidence',
    category: 'factcheck',
    description:
      'Claim–evidence pairs from Snopes, covering a wide range of viral myths, hoaxes, and urban legends with linked supporting/refuting evidence.',
    whyWeUseIt:
      'Snopes covers internet hoaxes that spread through coordinated forwarding — exactly the pattern TrapNet is designed to detect — making these labels directly applicable.',
    source: 'Nicozwy / GitHub',
    url: 'https://github.com/Nicozwy/CofCED',
    tags: ['Fact-Checking', 'Hoaxes', 'Snopes', 'Evidence Retrieval'],
    usedInTrapNet: true,
  },
  {
    id: 'pheme-plus',
    name: 'PHEME PLUS',
    category: 'factcheck',
    description:
      'An extended version of the PHEME dataset with additional annotated rumour threads, expanded veracity labels, and richer contextual metadata.',
    whyWeUseIt:
      'Provides higher-quality and more diverse labelled rumour threads than the original PHEME, improving the GNN\'s ability to generalize across topic domains.',
    source: 'JohnNLP / GitHub',
    url: 'https://github.com/JohnNLP/PhemePlus',
    tags: ['Twitter', 'Rumour', 'Extended', 'Veracity'],
    usedInTrapNet: true,
  },
];

// ── Category colour map ───────────────────────────────────────────────────────

const CAT_STYLES: Record<string, { bg: string; text: string; border: string }> = {
  comments:   { bg: 'bg-sky-50',     text: 'text-sky-700',     border: 'border-sky-200' },
  multimodal: { bg: 'bg-violet-50',  text: 'text-violet-700',  border: 'border-violet-200' },
  propagation:{ bg: 'bg-amber-50',   text: 'text-amber-700',   border: 'border-amber-200' },
  social:     { bg: 'bg-emerald-50', text: 'text-emerald-700', border: 'border-emerald-200' },
  video:      { bg: 'bg-rose-50',    text: 'text-rose-700',    border: 'border-rose-200' },
  factcheck:  { bg: 'bg-teal-50',    text: 'text-teal-700',    border: 'border-teal-200' },
};

function CategoryBadge({ cat }: { cat: string }) {
  const s = CAT_STYLES[cat] ?? { bg: 'bg-gray-50', text: 'text-gray-700', border: 'border-gray-200' };
  const label = CATEGORIES.find((c) => c.id === cat)?.label ?? cat;
  return (
    <span className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-semibold ${s.bg} ${s.text} ${s.border}`}>
      {label}
    </span>
  );
}

function StatusBadge({ used }: { used: boolean }) {
  if (used) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-teal-50 border border-teal-200 px-2 py-0.5 text-[10px] font-bold text-teal-700">
        <span className="h-1.5 w-1.5 rounded-full bg-teal-500 inline-block" />
        Integrated
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-gray-50 border border-gray-200 px-2 py-0.5 text-[10px] font-semibold text-gray-500">
      <span className="h-1.5 w-1.5 rounded-full bg-gray-300 inline-block" />
      Reference
    </span>
  );
}

// ── DatasetCard ───────────────────────────────────────────────────────────────

function DatasetCard({ ds }: { ds: Dataset }) {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-xl tn-card flex flex-col gap-3 p-5 transition hover:shadow-md">
      {/* Header row */}
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex-1 min-w-0">
          <h3 className="text-sm font-bold tn-text-main leading-snug">{ds.name}</h3>
          <p className="mt-0.5 text-[11px] tn-text-muted">{ds.source}</p>
        </div>
        <StatusBadge used={ds.usedInTrapNet} />
      </div>

      {/* Badges row */}
      <div className="flex flex-wrap gap-1.5">
        <CategoryBadge cat={ds.category} />
        {ds.size && (
          <span className="rounded-full border border-gray-200 bg-gray-50 px-2 py-0.5 text-[10px] text-gray-500">
            {ds.size}
          </span>
        )}
        {ds.tags.map((t) => (
          <span
            key={t}
            className="rounded-full border border-slate-100 bg-slate-50 px-2 py-0.5 text-[10px] text-slate-500"
          >
            {t}
          </span>
        ))}
      </div>

      {/* Description */}
      <p className="text-xs tn-text-muted leading-relaxed">{ds.description}</p>

      {/* Why we use it — toggled */}
      {ds.usedInTrapNet && (
        <button
          type="button"
          onClick={() => setExpanded((p) => !p)}
          className="flex items-center gap-1.5 text-left text-xs font-semibold text-teal-700 hover:text-teal-800 transition cursor-pointer"
        >
          <Info className="h-3.5 w-3.5 flex-shrink-0" />
          {expanded ? 'Hide' : 'How TrapNet uses this dataset'}
        </button>
      )}
      {expanded && (
        <div className="rounded-lg border border-teal-100 bg-teal-50 px-3.5 py-2.5 text-xs text-teal-800 leading-relaxed">
          {ds.whyWeUseIt}
        </div>
      )}

      {/* Footer link */}
      <a
        href={ds.url}
        target="_blank"
        rel="noopener noreferrer"
        className="mt-auto inline-flex items-center gap-1.5 self-start rounded-lg border border-teal-200 bg-teal-50 px-3 py-1.5 text-xs font-semibold text-teal-700 hover:bg-teal-100 transition"
      >
        View Dataset
        <ExternalLink className="h-3 w-3" />
      </a>
    </div>
  );
}

// ── Main Tab ──────────────────────────────────────────────────────────────────

export const DatasetsTab: React.FC = () => {
  const [activeCategory, setActiveCategory] = useState('all');
  const [query, setQuery] = useState('');

  const filtered = DATASETS.filter((ds) => {
    const catMatch = activeCategory === 'all' || ds.category === activeCategory;
    const q = query.toLowerCase();
    const textMatch =
      !q ||
      ds.name.toLowerCase().includes(q) ||
      ds.description.toLowerCase().includes(q) ||
      ds.tags.some((t) => t.toLowerCase().includes(q));
    return catMatch && textMatch;
  });

  const integratedCount = DATASETS.filter((d) => d.usedInTrapNet).length;
  const totalCount = DATASETS.length;

  return (
    <div className="space-y-5">

      {/* Hero banner */}
      <div className="rounded-xl tn-card p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h2 className="text-lg font-extrabold tn-text-main">Research Datasets</h2>
            <p className="mt-1 max-w-2xl text-sm tn-text-muted leading-relaxed">
              TrapNet draws on {integratedCount} curated public datasets — covering Instagram comments, Twitter
              rumours, multimodal fake news, cross-platform propagation, fake videos, and fact-checked
              claims — to train and benchmark every part of the detection pipeline.
            </p>
          </div>
          <div className="flex gap-3">
            <div className="rounded-xl border border-teal-200 bg-teal-50 px-4 py-3 text-center">
              <div className="text-2xl font-extrabold text-teal-700">{integratedCount}</div>
              <div className="text-[11px] text-teal-600 font-semibold">Integrated</div>
            </div>
            <div className="rounded-xl border border-gray-200 bg-gray-50 px-4 py-3 text-center">
              <div className="text-2xl font-extrabold text-gray-600">{totalCount}</div>
              <div className="text-[11px] text-gray-500 font-semibold">Total Listed</div>
            </div>
          </div>
        </div>

        {/* What "Integrated" means */}
        <div className="mt-4 flex flex-wrap gap-4 text-xs tn-text-muted">
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-teal-500 inline-block" />
            <strong className="tn-text-main">Integrated</strong> — actively used to train or evaluate TrapNet
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-gray-300 inline-block" />
            <strong className="tn-text-main">Reference</strong> — listed for completeness; not yet wired into the pipeline
          </span>
        </div>
      </div>

      {/* How the pipeline uses data */}
      <div className="rounded-xl tn-card p-5">
        <h3 className="text-sm font-bold tn-text-main mb-3">How Each Dataset Feeds the Pipeline</h3>
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {[
            {
              step: '1 · Vision & Avatar CNN',
              colour: 'border-violet-200 bg-violet-50 text-violet-800',
              text: 'Image Verification Corpus and Weibo Multimodal teach the Avatar CNN to spot reused, cropped, or brightness-adjusted profile pictures — the visual fingerprint of impersonator accounts.',
            },
            {
              step: '2 · NLP & Stylometry',
              colour: 'border-sky-200 bg-sky-50 text-sky-800',
              text: 'Instagram Comments Sentiment, RumourEval 2019, Twitter15/16, and both FakeNewsNet sets calibrate the comment classifier and stylometry engine across sentiment, stance, and promotion patterns.',
            },
            {
              step: '3 · Graph Neural Network',
              colour: 'border-amber-200 bg-amber-50 text-amber-800',
              text: 'PHEME, PHEME PLUS, Twitter15/16, and the Chinese Rumour dataset provide labelled propagation trees and social graphs that train the GraphSAGE GNN on coordination topology.',
            },
            {
              step: '4 · Cross-Modal Fusion',
              colour: 'border-emerald-200 bg-emerald-50 text-emerald-800',
              text: 'PolitiFact and GossipCop (FakeNewsNet) supply real-world account-level social-context features that the HistGradientBoosting fusion model uses to combine Vision, NLP, and Graph scores.',
            },
            {
              step: '5 · Fact-Checking Evidence',
              colour: 'border-teal-200 bg-teal-50 text-teal-800',
              text: 'CofCED (PolitiFact + Snopes) provides claim–evidence pairs so TrapNet can link suspicious posts to external refuting or supporting sources in its provenance cards.',
            },
            {
              step: '6 · Sentiment Baseline',
              colour: 'border-rose-200 bg-rose-50 text-rose-800',
              text: 'The Instagram Comments Sentiment dataset sets the organic engagement baseline — comments labelled by humans, AI, and hybrid raters — so the system knows what genuine reactions look like before flagging anything suspicious.',
            },
          ].map(({ step, colour, text }) => (
            <div key={step} className={`rounded-xl border p-4 ${colour}`}>
              <div className="font-bold text-xs mb-1.5">{step}</div>
              <p className="text-xs leading-relaxed opacity-90">{text}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Filter bar */}
      <div className="flex flex-wrap items-center gap-3">
        {/* Search */}
        <div className="relative flex-1 min-w-[200px] max-w-sm">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 tn-text-faint" />
          <input
            type="text"
            placeholder="Search datasets…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            className="w-full rounded-lg border py-2 pl-8 pr-3 text-xs tn-text-main focus:outline-none focus:ring-2 focus:ring-teal-400"
            style={{ borderColor: 'var(--border-card)', backgroundColor: 'var(--bg-card)' }}
          />
        </div>

        {/* Category pills */}
        <div className="flex flex-wrap items-center gap-1.5">
          <Filter className="h-3.5 w-3.5 tn-text-faint flex-shrink-0" />
          {CATEGORIES.map((cat) => {
            const Icon = cat.icon;
            const active = activeCategory === cat.id;
            return (
              <button
                key={cat.id}
                type="button"
                onClick={() => setActiveCategory(cat.id)}
                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] font-semibold transition cursor-pointer ${
                  active
                    ? 'bg-teal-600 text-white shadow-sm'
                    : 'tn-pill tn-text-muted hover:bg-teal-500/10'
                }`}
              >
                <Icon className="h-3 w-3" />
                {cat.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Count line */}
      <p className="text-xs tn-text-faint">
        Showing <strong className="tn-text-main">{filtered.length}</strong> of{' '}
        <strong className="tn-text-main">{totalCount}</strong> datasets
      </p>

      {/* Grid */}
      {filtered.length === 0 ? (
        <div className="rounded-xl tn-card p-10 text-center text-sm tn-text-muted">
          No datasets match your search. Try a different keyword or category.
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {filtered.map((ds) => (
            <DatasetCard key={ds.id} ds={ds} />
          ))}
        </div>
      )}
    </div>
  );
};
