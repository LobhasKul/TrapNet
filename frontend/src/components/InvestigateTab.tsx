/**
 * InvestigateTab — combines Profile Analyzer, Email Fraud Detector,
 * and Screenshot Lab into one unified "Investigate" tab with sub-navigation.
 *
 * The three tools sit under a single friendly header so users don't
 * need to know the difference upfront — they just pick what they have
 * (a link, an email, or a screenshot) and go.
 */
import React, { useEffect, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import {
  AlertTriangle,
  Bot,
  BookmarkPlus,
  Camera,
  CheckCircle2,
  Clock,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  Fingerprint,
  FolderOpen,
  GitFork,
  Globe,
  Link2,
  Loader2,
  Lock,
  Mail,
  Maximize2,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  UploadCloud,
  UserCheck,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  EmailAnalysisResult,
  ImageForensicsReport,
  ProfileAnalysisResult,
  SampleItem,
  ScreenshotAnalysisResult,
} from '../types';

// ── helpers ───────────────────────────────────────────────────────────────────
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

interface AttributionStats {
  suspiciousComments?: number;
  flaggedAccounts?: number;
  clusters?: number;
  bridges?: number;
}

const ImageForensicsCard: React.FC<{
  forensics?: ImageForensicsReport;
  title?: string;
  stats?: AttributionStats;
}> = ({ forensics, title, stats }) => {
  if (!forensics) return null;
  const { files, locale_clues } = forensics;
  const localeParts = [
    ...locale_clues.phone_country_clues,
    ...locale_clues.currency_locale_clues,
    ...(locale_clues.timestamp_clues.length > 0
      ? [`${locale_clues.timestamp_clues.length} timestamp(s): ${locale_clues.timestamp_clues.slice(0, 3).join(', ')}`]
      : []),
  ];
  const localeSummary = localeParts.length > 0 ? localeParts.join(' · ') : 'Clock sync & platform layout cues';
  const rawExifCount = files.filter(f => f.exif_present || f.gps_coordinates).length;

  const steps = [
    {
      icon: Fingerprint,
      color: 'text-teal-700 bg-teal-50 border-teal-200',
      step: '1. Visual DNA (CNN + dHash)',
      metric: files.length > 0 ? `${files.length} perceptual hash(es)` : 'Avatar CNN active',
      desc: 'Matches reused profile pictures & identical cropped/re-encoded images even after EXIF removal.',
    },
    {
      icon: ShieldAlert,
      color: 'text-rose-700 bg-rose-50 border-rose-200',
      step: '2. Language & Handle DNA',
      metric: stats?.suspiciousComments !== undefined ? `${stats.suspiciousComments} spam template(s)` : 'Sentence-BERT active',
      desc: 'Catches scripted copy-paste spam, paraphrased bot variations & homoglyph lookalikes without user telemetry.',
    },
    {
      icon: Clock,
      color: 'text-amber-700 bg-amber-50 border-amber-200',
      step: '3. Burst Timing & Locale',
      metric: localeSummary,
      desc: 'Correlates synchronized comment bursts, currency/phone prefixes & timezones across uploaded images.',
    },
    {
      icon: GitFork,
      color: 'text-indigo-700 bg-indigo-50 border-indigo-200',
      step: '4. Graph Ring Reconstruction',
      metric: stats?.clusters !== undefined ? `${stats.clusters} ring(s) · ${stats.bridges ?? 0} bridge(s)` : 'GraphSAGE topology',
      desc: 'Proves coordinated attribution via cross-post co-activity & shared targets — zero IP, MAC, or GPS needed.',
    },
  ];

  return (
    <div className="rounded-xl tn-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-sm font-bold tn-text-main">
          <Fingerprint className="h-4 w-4 text-teal-600" />
          {title || 'Zero-Telemetry Attribution — How TrapNet Identifies Fakes Without IP, MAC, or GPS'}
        </div>
        <span className="rounded-full border border-teal-200 bg-teal-50 px-2.5 py-0.5 text-[10px] font-bold text-teal-700 uppercase">
          Core Novelty
        </span>
      </div>

      <p className="text-xs tn-text-muted leading-relaxed">
        Social media platforms strip hardware <strong>MAC</strong>, uploader <strong>IP</strong>, and camera <strong>EXIF GPS</strong> on upload.
        Instead of getting blocked by missing telemetry, TrapNet attributes fake accounts &amp; bot rings through four privacy-preserving forensic layers:
      </p>

      {/* 4-Stage Novelty Process */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {steps.map(({ icon: Icon, color, step, metric, desc }) => (
          <div key={step} className="rounded-xl tn-subtle p-3.5 space-y-1.5 flex flex-col">
            <div className="flex items-center gap-2">
              <span className={`inline-flex h-6 w-6 items-center justify-center rounded-lg border ${color}`}>
                <Icon className="h-3.5 w-3.5" />
              </span>
              <span className="text-xs font-bold tn-text-main">{step}</span>
            </div>
            <div className="text-[11px] font-semibold text-teal-700">{metric}</div>
            <p className="text-[11px] tn-text-faint leading-relaxed">{desc}</p>
          </div>
        ))}
      </div>

      {/* Compact Per-File Integrity Table */}
      {files.length > 0 && (
        <div className="rounded-xl border border-[var(--border-card)] overflow-hidden">
          <div className="px-3.5 py-2 tn-subtle flex flex-wrap items-center justify-between gap-2 text-[11px] border-b border-[var(--border-card)]">
            <span className="font-bold tn-text-main">Evidence Chain &amp; Perceptual Fingerprints ({files.length} file{files.length !== 1 ? 's' : ''})</span>
            <span className="tn-text-faint">
              Raw EXIF/GPS present: <strong>{rawExifCount}/{files.length}</strong> (remaining CDN-stripped → attributed via Layers 1–4 above)
            </span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[11px]">
              <thead>
                <tr className="border-b border-[var(--border-card)] tn-text-faint">
                  <th className="py-2 px-3 font-semibold">File</th>
                  <th className="py-2 px-3 font-semibold">Format / Size</th>
                  <th className="py-2 px-3 font-semibold">Perceptual dHash</th>
                  <th className="py-2 px-3 font-semibold">SHA-256</th>
                  <th className="py-2 px-3 font-semibold">EXIF / GPS</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-card)]">
                {files.map((f, idx) => (
                  <tr key={idx}>
                    <td className="py-1.5 px-3 font-medium tn-text-main truncate max-w-[180px]">{f.filename}</td>
                    <td className="py-1.5 px-3 font-mono tn-text-muted">{f.format || 'IMG'} · {f.dimensions || '—'}</td>
                    <td className="py-1.5 px-3 font-mono text-teal-700">{f.dhash || '—'}</td>
                    <td className="py-1.5 px-3 font-mono tn-text-faint">{f.sha256_short || '—'}</td>
                    <td className="py-1.5 px-3">
                      {f.gps_coordinates ? (
                        <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-bold text-emerald-700">
                          GPS {f.gps_coordinates.lat}, {f.gps_coordinates.lon}
                        </span>
                      ) : f.exif_present ? (
                        <span className="rounded-full bg-teal-50 border border-teal-200 px-2 py-0.5 text-[10px] font-semibold text-teal-700">
                          {f.device || f.software || 'EXIF present'}
                        </span>
                      ) : (
                        <span className="rounded-full tn-pill px-2 py-0.5 text-[10px] tn-text-faint">
                          CDN-stripped
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

type SubTab = 'profile' | 'email' | 'screenshot';

const SUB_TABS: { id: SubTab; label: string; icon: React.FC<{ className?: string }>; hint: string }[] = [
  { id: 'profile',    label: 'Check a Profile',  icon: Link2,   hint: 'Paste any social media profile link' },
  { id: 'email',      label: 'Check an Email',   icon: Mail,    hint: 'Paste a suspicious email to scan it' },
  { id: 'screenshot', label: 'Scan Screenshots', icon: Camera,  hint: 'Upload screenshots and detect bots' },
];

// ── props ─────────────────────────────────────────────────────────────────────
interface Props {
  samples: SampleItem[];
  selectedSamples: Set<string>;
  onToggleSample: (path: string) => void;
  onSelectAllInstagram: () => void;
  onClear: () => void;
  autoRunSignal: number;
}

// ═══════════════════════════════════════════════════════════════════════════════
// PROFILE PANEL
// ═══════════════════════════════════════════════════════════════════════════════
const ProfilePanel: React.FC = () => {
  const [url, setUrl] = useState('https://instagram.com/zoenair');
  const [followers, setFollowers] = useState('');
  const [following, setFollowing] = useState('');
  const [postsCount, setPostsCount] = useState('');
  const [bio, setBio] = useState('');
  const [contentsText, setContentsText] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [presets, setPresets] = useState<{ label: string; url: string; tag: string }[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<ProfileAnalysisResult | null>(null);

  useEffect(() => {
    fetch('/api/profile-presets').then(r => r.json()).then(d => setPresets(d.presets || [])).catch(() => {});
  }, []);

  const run = async (overrideUrl?: string) => {
    const target = (overrideUrl ?? url).trim();
    if (!target) { setError('Enter a social media profile link.'); return; }
    setLoading(true); setError(null);
    try {
      const fd = new FormData();
      fd.append('url', target);
      fd.append('followers', followers); fd.append('following', following);
      fd.append('posts_count', postsCount); fd.append('bio', bio);
      fd.append('contents_text', contentsText);
      files.forEach(f => fd.append('files', f));
      const res = await fetch('/api/analyze-profile', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed');
      setReport(data);
    } catch (e) { setError(e instanceof Error ? e.message : 'Error'); }
    finally { setLoading(false); }
  };

  const safetyColor = (s: ProfileAnalysisResult['verdict']['safety']) => {
    if (s === 'SAFE')   return 'bg-emerald-50 text-emerald-700 border-emerald-200';
    if (s === 'CAUTION') return 'bg-amber-50 text-amber-700 border-amber-200';
    if (s === 'UNSAFE') return 'bg-rose-50 text-rose-700 border-rose-200';
    return 'tn-pill tn-text-muted';
  };

  return (
    <div className="space-y-4">
      {/* Input card */}
      <div className="rounded-xl tn-card p-5 space-y-4">
        <p className="text-xs tn-text-muted">
          Paste any social media profile URL — Instagram, YouTube, GitHub, Bluesky, and Threads are
          fetched live. For Twitter, TikTok, Facebook, or LinkedIn, add a screenshot or fill in
          the stats you can see.
        </p>

        {/* Quick test presets */}
        {presets.length > 0 && (
          <div className="flex flex-wrap gap-2 items-center">
            <span className="text-[11px] font-semibold tn-text-faint uppercase">Try an example:</span>
            {presets.slice(0, 6).map(p => (
              <button key={p.url} type="button"
                onClick={() => { setUrl(p.url); run(p.url); }}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs tn-pill tn-text-main hover:border-teal-400 cursor-pointer">
                {p.label}
                <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-[10px] font-bold text-teal-700">{p.tag}</span>
              </button>
            ))}
          </div>
        )}

        {/* URL input */}
        <div className="flex gap-2">
          <div className="relative flex-1">
            <Link2 className="absolute left-3 top-2.5 h-4 w-4 tn-text-faint pointer-events-none" />
            <input type="text" value={url} onChange={e => setUrl(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && run()}
              placeholder="https://www.instagram.com/username"
              className="w-full rounded-lg py-2 pl-9 pr-3 text-xs tn-subtle tn-text-main focus:outline-none focus:ring-2 focus:ring-teal-400" />
          </div>
          <button type="button" disabled={loading} onClick={() => run()}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50 cursor-pointer">
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Globe className="h-4 w-4" />}
            {loading ? 'Checking…' : 'Check Profile'}
          </button>
        </div>

        {/* Optional extra info */}
        <details className="rounded-xl tn-subtle p-3">
          <summary className="cursor-pointer text-xs font-semibold tn-text-main">
            + Add screenshot or stats (for login-gated platforms like LinkedIn / Facebook)
          </summary>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-4">
            {[['Followers', followers, setFollowers, 'e.g. 1250'], ['Following', following, setFollowing, 'e.g. 1800'], ['Posts', postsCount, setPostsCount, 'e.g. 24']].map(([label, val, setter, ph]) => (
              <label key={label as string} className="text-xs tn-text-muted">
                {label as string}
                <input type="text" value={val as string} onChange={e => (setter as (v: string) => void)(e.target.value)}
                  placeholder={ph as string}
                  className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main text-xs" />
              </label>
            ))}
            <label className="text-xs tn-text-muted">
              Screenshot
              <label className="mt-1 flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 tn-pill tn-text-main text-xs">
                <UploadCloud className="h-3.5 w-3.5 text-teal-600" />
                {files.length ? `${files.length} file(s)` : 'Choose image'}
                <input type="file" accept="image/*" multiple className="hidden"
                  onChange={e => setFiles(Array.from(e.target.files || []))} />
              </label>
            </label>
          </div>
          <div className="mt-2 grid grid-cols-1 gap-2 md:grid-cols-2">
            <label className="text-xs tn-text-muted">Bio / Headline
              <input type="text" value={bio} onChange={e => setBio(e.target.value)}
                placeholder="Profile bio..." className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main text-xs" />
            </label>
            <label className="text-xs tn-text-muted">Sample posts / comments (one per line)
              <textarea rows={2} value={contentsText} onChange={e => setContentsText(e.target.value)}
                placeholder="Paste recent captions or comments..."
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main text-xs" />
            </label>
          </div>
        </details>

        {/* Private account guidance tip */}
        <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900">
          <Lock className="h-3.5 w-3.5 shrink-0 mt-0.5 text-amber-600" />
          <span>
            <strong>Private fake account?</strong> Platforms hide private posts behind login walls, so upload a screenshot of their visible profile card (handle, follower/following counts, avatar, bio) under <em>Manual stats &amp; screenshots</em> below — and upload screenshots of their public comments on other posts in <strong>Scan Screenshots</strong>.
          </span>
        </div>

        {error && <div className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</div>}
      </div>

      {/* Results */}
      {report && (
        <div className="space-y-4">
          {report.access_notice && (
            <div className="flex gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-600" />
              <div><strong>{report.data_source} notice:</strong> {report.access_notice}</div>
            </div>
          )}
          {report.is_likely_private_or_gated && !report.access_notice && (
            <div className="flex gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-800">
              <Lock className="h-4 w-4 shrink-0 mt-0.5 text-amber-600" />
              <div>
                <strong>Private / Limited Profile Strategy:</strong> TrapNet still checks handle homoglyph impersonation, follower/following farm ratios, bio links, and avatar CNN reuse without bypassing login controls. For hidden accounts posting spam elsewhere, upload screenshots of those public comments in <strong>Scan Screenshots</strong>.
              </div>
            </div>
          )}

          {/* Profile header */}
          <div className="rounded-xl tn-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                {report.avatar_url
                  ? <img src={report.avatar_url} alt={report.handle} className="h-16 w-16 rounded-full border-2 border-teal-400 object-cover" />
                  : <div className="h-16 w-16 rounded-full tn-pill grid place-items-center text-lg font-bold tn-text-main">{report.handle.slice(1,3).toUpperCase()}</div>
                }
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-lg font-extrabold tn-text-main">{report.display_name}</span>
                    <span className="font-mono text-xs tn-text-muted">{report.handle}</span>
                    <span className="rounded px-2 py-0.5 text-[10px] font-semibold uppercase tn-pill tn-text-faint">{report.platform}</span>
                  </div>
                  <p className="mt-1 text-xs tn-text-muted">{report.bio || 'No bio'}</p>
                </div>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <div className={`rounded-xl border px-4 py-2.5 text-center ${safetyColor(report.verdict.safety)}`}>
                  <div className="text-[10px] font-semibold uppercase">Verdict</div>
                  <div className="text-sm font-extrabold">{report.verdict.safety} · {report.verdict.quality}</div>
                </div>
                <div className="rounded-xl tn-subtle px-4 py-2.5 text-center">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Type</div>
                  <div className="flex items-center gap-1 text-sm font-extrabold tn-text-main">
                    {report.verdict.identity_type.includes('REAL') ? <UserCheck className="h-4 w-4 text-emerald-600" /> : <Bot className="h-4 w-4 text-rose-500" />}
                    {report.verdict.identity_type}
                  </div>
                </div>
                <div className="rounded-xl tn-subtle px-4 py-2.5 text-center">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Risk</div>
                  <div className="text-sm font-extrabold text-rose-600">{pct(report.verdict.risk_score)}</div>
                </div>
                <button type="button" onClick={() => { const b = new Blob([JSON.stringify(report,null,2)],{type:'application/json'}); const u=URL.createObjectURL(b); const a=document.createElement('a'); a.href=u; a.download=`profile_${report.handle}.json`; a.click(); URL.revokeObjectURL(u); }}
                  className="inline-flex items-center gap-1.5 rounded-lg tn-pill px-3 py-2 text-xs font-semibold tn-text-main cursor-pointer">
                  <Download className="h-3.5 w-3.5" /> Export
                </button>
              </div>
            </div>
          </div>

          {/* Stats + Findings */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              ['Followers', report.stats.followers.toLocaleString(), 'tn-text-main'],
              ['Following', report.stats.following.toLocaleString(), 'tn-text-main'],
              ['Ratio', `${report.stats.follower_following_ratio}×`, 'text-teal-600'],
              ['Posts', report.stats.posts_count.toLocaleString(), 'tn-text-main'],
              ['Repetition', pct(report.content_analysis.repetition_score), 'text-amber-600'],
              ['AI Score', pct(report.content_analysis.ai_pattern_score), 'text-indigo-600'],
            ].map(([label, val, colour]) => (
              <div key={label as string} className="rounded-xl tn-card p-3.5">
                <div className="text-[11px] uppercase tn-text-muted">{label as string}</div>
                <div className={`mt-1 text-xl font-extrabold ${colour as string}`}>{val as string}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl tn-card p-5 space-y-2">
              <h3 className="text-sm font-bold tn-text-main">What we found</h3>
              {report.findings.map((f, i) => (
                <div key={i} className="flex items-start gap-2 rounded-lg p-2.5 tn-subtle text-xs">
                  {report.verdict.safety === 'SAFE' ? <ShieldCheck className="h-4 w-4 text-emerald-600 mt-0.5 shrink-0" /> : <ShieldAlert className="h-4 w-4 text-rose-500 mt-0.5 shrink-0" />}
                  <span className="tn-text-main">{f}</span>
                </div>
              ))}
              {report.impersonation_match && (
                <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs">
                  <strong className="text-amber-700">⚠ Impersonation Alert</strong>
                  <div className="mt-1 tn-text-main">Copies <strong>{report.impersonation_match.target_handle}</strong> ({report.impersonation_match.target_followers.toLocaleString()} followers)</div>
                </div>
              )}
            </div>
            <div className="rounded-xl tn-card p-5">
              <h3 className="mb-3 text-sm font-bold tn-text-main">Content Audit</h3>
              {report.content_analysis.items.length === 0
                ? <p className="text-xs tn-text-muted">No posts found. Add sample posts above to audit content.</p>
                : <div className="max-h-64 overflow-auto space-y-1.5">
                    {report.content_analysis.items.map((it, i) => (
                      <div key={i} className="flex items-center justify-between gap-2 rounded-lg px-3 py-2 tn-subtle text-xs">
                        <span className="tn-text-main flex-1 min-w-0 truncate">{it.text}</span>
                        <span className={`flex-shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold ${it.flagged ? 'bg-rose-50 text-rose-600 border border-rose-200' : 'bg-emerald-50 text-emerald-700 border border-emerald-200'}`}>
                          {it.flagged ? 'FLAGGED' : 'CLEAN'}
                        </span>
                      </div>
                    ))}
                  </div>
              }
            </div>
          </div>

          <ImageForensicsCard forensics={report.image_forensics} />
        </div>
      )}
    </div>
  );
};

// ═══════════════════════════════════════════════════════════════════════════════
// EMAIL PANEL
// ═══════════════════════════════════════════════════════════════════════════════
interface EmailPreset { label: string; tag: string; sender_email: string; display_name: string; subject: string; body: string; }

const EmailPanel: React.FC = () => {
  const [senderEmail, setSenderEmail] = useState('security-alert@paypa1-verify.xyz');
  const [displayName, setDisplayName] = useState('PayPal Security Team');
  const [subject, setSubject] = useState('URGENT: Your account is suspended within 24 hours');
  const [body, setBody] = useState('Action required immediately. Unauthorized login detected. Verify your identity at http://paypa1-verify.xyz/login to prevent account lock.');
  const [rawHeaders, setRawHeaders] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [presets, setPresets] = useState<EmailPreset[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<EmailAnalysisResult | null>(null);

  useEffect(() => {
    fetch('/api/email-presets').then(r => r.json()).then(d => setPresets(d.presets || [])).catch(() => {});
  }, []);

  const run = async (override?: Partial<EmailPreset>) => {
    setLoading(true); setError(null);
    try {
      const fd = new FormData();
      fd.append('sender_email', override?.sender_email ?? senderEmail);
      fd.append('display_name', override?.display_name ?? displayName);
      fd.append('subject', override?.subject ?? subject);
      fd.append('body', override?.body ?? body);
      fd.append('raw_headers', override ? '' : rawHeaders);
      if (!override) files.forEach(f => fd.append('files', f));
      const res = await fetch('/api/analyze-email', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Failed');
      setReport(data);
    } catch (e) { setError(e instanceof Error ? e.message : 'Error'); }
    finally { setLoading(false); }
  };

  const safetyStyle = (s: EmailAnalysisResult['verdict']['safety']) => {
    if (s === 'SAFE') return 'bg-emerald-50 text-emerald-700 border-emerald-200';
    if (s === 'CAUTION') return 'bg-amber-50 text-amber-700 border-amber-200';
    if (s === 'UNSAFE') return 'bg-rose-50 text-rose-700 border-rose-200';
    return 'tn-pill tn-text-muted';
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl tn-card p-5 space-y-4">
        <p className="text-xs tn-text-muted">
          Paste a suspicious email — the sender address, subject line, and message body.
          TrapNet checks for fake brands, urgent threats, phishing links, and known scam patterns.
        </p>

        {presets.length > 0 && (
          <div className="flex flex-wrap gap-2 items-center">
            <span className="text-[11px] font-semibold tn-text-faint uppercase">Try an example:</span>
            {presets.map(p => (
              <button key={p.label} type="button"
                onClick={() => { setSenderEmail(p.sender_email); setDisplayName(p.display_name); setSubject(p.subject); setBody(p.body); setFiles([]); run(p); }}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs tn-pill tn-text-main cursor-pointer">
                {p.label}
                <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-[10px] font-bold text-teal-700">{p.tag}</span>
              </button>
            ))}
          </div>
        )}

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <label className="text-xs tn-text-muted">Sender Email
            <input type="text" value={senderEmail} onChange={e => setSenderEmail(e.target.value)}
              placeholder="e.g. alert@paypa1-verify.xyz"
              className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main text-xs focus:outline-none focus:ring-2 focus:ring-teal-400" />
          </label>
          <label className="text-xs tn-text-muted">Sender Name
            <input type="text" value={displayName} onChange={e => setDisplayName(e.target.value)}
              placeholder="e.g. PayPal Security Team"
              className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main text-xs focus:outline-none focus:ring-2 focus:ring-teal-400" />
          </label>
          <label className="text-xs tn-text-muted">Upload Email Screenshot (optional)
            <label className="mt-1 flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-2 tn-pill tn-text-main text-xs w-full justify-center">
              <UploadCloud className="h-4 w-4 text-teal-600" />
              {files.length ? `${files.length} file(s)` : 'Upload screenshot'}
              <input type="file" accept="image/*" multiple className="hidden" onChange={e => setFiles(Array.from(e.target.files || []))} />
            </label>
          </label>
        </div>

        <label className="block text-xs tn-text-muted">Subject Line
          <input type="text" value={subject} onChange={e => setSubject(e.target.value)}
            placeholder="Email subject..."
            className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main text-xs focus:outline-none focus:ring-2 focus:ring-teal-400" />
        </label>
        <label className="block text-xs tn-text-muted">Email Body &amp; Links
          <textarea rows={4} value={body} onChange={e => setBody(e.target.value)}
            placeholder="Paste the full email text and any links..."
            className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main text-xs focus:outline-none focus:ring-2 focus:ring-teal-400" />
        </label>

        <details className="rounded-xl tn-subtle p-3">
          <summary className="cursor-pointer text-xs font-semibold tn-text-muted">
            Raw Email Headers (optional — extract SMTP relay IPs &amp; SPF/DKIM/DMARC auth)
          </summary>
          <textarea rows={3} value={rawHeaders} onChange={e => setRawHeaders(e.target.value)}
            placeholder="Paste raw Received:, Authentication-Results:, Return-Path: headers..."
            className="mt-2 w-full rounded-lg px-3 py-2 tn-card tn-text-main font-mono text-[11px] focus:outline-none focus:ring-2 focus:ring-teal-400" />
        </details>

        <div className="flex flex-wrap items-center justify-between gap-2">
          {error ? <div className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</div> : <div />}
          <button type="button" disabled={loading} onClick={() => run()}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50 cursor-pointer">
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Mail className="h-4 w-4" />}
            {loading ? 'Checking…' : 'Check Email Safety'}
          </button>
        </div>
      </div>

      {report && (
        <div className="space-y-4">
          <div className="rounded-xl tn-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-lg font-extrabold tn-text-main">{report.display_name}</span>
                  <span className="font-mono text-xs tn-text-muted">&lt;{report.sender_email}&gt;</span>
                </div>
                <p className="mt-0.5 text-xs font-medium tn-text-main">Subject: {report.subject}</p>
              </div>
              <div className="flex flex-wrap gap-2.5">
                <div className={`rounded-xl border px-4 py-2.5 text-center ${safetyStyle(report.verdict.safety)}`}>
                  <div className="text-[10px] font-semibold uppercase">Verdict</div>
                  <div className="text-sm font-extrabold">{report.verdict.safety} · {report.verdict.quality}</div>
                </div>
                <div className="rounded-xl tn-subtle px-4 py-2.5 text-center">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Threat</div>
                  <div className="flex items-center gap-1 text-sm font-extrabold tn-text-main">
                    {report.verdict.safety === 'SAFE' ? <ShieldCheck className="h-4 w-4 text-emerald-500" /> : <ShieldAlert className="h-4 w-4 text-rose-500" />}
                    {report.verdict.threat_type}
                  </div>
                </div>
                <div className="rounded-xl tn-subtle px-4 py-2.5 text-center">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Fraud Risk</div>
                  <div className="text-sm font-extrabold text-rose-600">{pct(report.verdict.risk_score)}</div>
                </div>
                <button type="button" onClick={() => { const b=new Blob([JSON.stringify(report,null,2)],{type:'application/json'}); const u=URL.createObjectURL(b); const a=document.createElement('a'); a.href=u; a.download=`email_audit.json`; a.click(); URL.revokeObjectURL(u); }}
                  className="inline-flex items-center gap-1.5 rounded-lg tn-pill px-3 py-2 text-xs font-semibold tn-text-main cursor-pointer">
                  <Download className="h-3.5 w-3.5" /> Export
                </button>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            {[
              ['Sender Domain Risk', pct(report.sender_audit.sender_risk), 'text-rose-600'],
              ['Urgency Signals', String(report.content_signals.urgency_hits), 'text-amber-600'],
              ['Financial Bait', String(report.content_signals.financial_bait_hits), 'text-indigo-600'],
              ['Suspicious Links', `${report.urls_audited.filter(u => u.suspicious).length} / ${report.urls_audited.length}`, 'tn-text-main'],
            ].map(([label, val, colour]) => (
              <div key={label as string} className="rounded-xl tn-card p-4">
                <div className="text-[11px] uppercase tn-text-muted">{label as string}</div>
                <div className={`mt-1 text-2xl font-extrabold ${colour as string}`}>{val as string}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div className="rounded-xl tn-card p-5 space-y-2">
              <h3 className="text-sm font-bold tn-text-main">What we found</h3>
              {report.findings.map((f, i) => (
                <div key={i} className="flex items-start gap-2 rounded-lg p-2.5 tn-subtle text-xs">
                  {report.verdict.safety === 'SAFE' ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500 mt-0.5 shrink-0" /> : <AlertTriangle className="h-3.5 w-3.5 text-amber-500 mt-0.5 shrink-0" />}
                  <span className="tn-text-main">{f}</span>
                </div>
              ))}
            </div>
            <div className="rounded-xl tn-card p-5 space-y-2">
              <h3 className="text-sm font-bold tn-text-main">Links Inside the Email</h3>
              {report.urls_audited.length === 0
                ? <p className="text-xs tn-text-muted">No URLs found.</p>
                : report.urls_audited.map((u, i) => (
                    <div key={i} className="rounded-lg p-3 tn-subtle text-xs space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono break-all tn-text-main flex-1 inline-flex items-center gap-1">
                          <ExternalLink className="h-3 w-3 shrink-0" />{u.url}
                        </span>
                        <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold flex-shrink-0 ${u.suspicious ? 'bg-rose-50 text-rose-600 border border-rose-200' : 'bg-emerald-50 text-emerald-700 border border-emerald-200'}`}>
                          {u.suspicious ? `⚠ SUSPICIOUS` : '✓ CLEAN'}
                        </span>
                      </div>
                      {u.flags.length > 0 && <div className="text-[11px] text-rose-600">{u.flags.join(' · ')}</div>}
                    </div>
                  ))
              }
            </div>
          </div>

          {report.header_network_audit && (
            <div className="rounded-xl tn-card p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-bold tn-text-main">
                  <Globe className="h-4 w-4 text-teal-600" />
                  Mail Server IP, Auth &amp; DNS Origin Audit
                </div>
                <div className="flex flex-wrap gap-1.5 text-[10px] font-bold">
                  {(['spf', 'dkim', 'dmarc'] as const).map(k => {
                    const st = report.header_network_audit!.auth_results[k];
                    const cls = st === 'pass'
                      ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                      : st === 'fail'
                      ? 'bg-rose-50 text-rose-600 border-rose-200'
                      : 'tn-pill tn-text-muted';
                    return (
                      <span key={k} className={`rounded-full border px-2 py-0.5 uppercase ${cls}`}>
                        {k}: {st}
                      </span>
                    );
                  })}
                </div>
              </div>
              <div className="grid grid-cols-1 gap-2 md:grid-cols-2 text-xs">
                <div className="rounded-lg tn-subtle p-3">
                  <div className="text-[11px] font-semibold tn-text-faint uppercase">Sender Domain Resolved IPs (DNS)</div>
                  <div className="font-mono mt-1 tn-text-main">
                    {report.header_network_audit.sender_domain_resolved_ips.length > 0
                      ? report.header_network_audit.sender_domain_resolved_ips.join(', ')
                      : 'No active public A-record resolved'}
                  </div>
                </div>
                <div className="rounded-lg tn-subtle p-3">
                  <div className="text-[11px] font-semibold tn-text-faint uppercase">SMTP Relay IPs (From Raw Headers)</div>
                  <div className="font-mono mt-1 tn-text-main">
                    {report.header_network_audit.relay_ips.length > 0
                      ? report.header_network_audit.relay_ips.map(r => `${r.ip} (${r.scope})`).join(' · ')
                      : 'Paste raw headers above to trace sending relay IPs'}
                  </div>
                </div>
              </div>
            </div>
          )}

          <ImageForensicsCard forensics={report.image_forensics} />
        </div>
      )}
    </div>
  );
};

// ═══════════════════════════════════════════════════════════════════════════════
// SCREENSHOT PANEL
// ═══════════════════════════════════════════════════════════════════════════════
const ScreenshotPanel: React.FC<{
  samples: SampleItem[];
  selectedSamples: Set<string>;
  onToggleSample: (p: string) => void;
  onSelectAllInstagram: () => void;
  onClear: () => void;
  autoRunSignal: number;
}> = ({ samples, selectedSamples, onToggleSample, onSelectAllInstagram, onClear, autoRunSignal }) => {
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ pct: number; msg: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ScreenshotAnalysisResult | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [savedCases, setSavedCases] = useState<{ case_id: string; title: string; flagged_accounts: number }[]>([]);
  const [caseTitle, setCaseTitle] = useState('');
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [zoomShot, setZoomShot] = useState<{ previewUrl: string; filename: string; layout: string } | null>(null);
  const [mapFilter, setMapFilter] = useState<'all' | 'flagged' | 'safe' | 'post'>('all');
  const [showAllMapEdges, setShowAllMapEdges] = useState(false);
  const [selectedMapNode, setSelectedMapNode] = useState<{ label: string; kind: string; flagged: number; score: number; commentCount: number } | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cyRef = useRef<HTMLDivElement | null>(null);
  const cyInstanceRef = useRef<cytoscape.Core | null>(null);

  const loadCases = () => {
    fetch('/api/cases').then(r => r.json()).then(d => setSavedCases(d.cases || [])).catch(() => {});
  };
  useEffect(() => { loadCases(); }, []);

  const run = async (overridePaths?: string[]) => {
    const paths = overridePaths ?? Array.from(selectedSamples);
    if (paths.length === 0 && uploadedFiles.length === 0) {
      setError('Select a sample or upload a screenshot first.');
      return;
    }
    setError(null); setSaveNotice(null); setLoading(true);
    setProgress({ pct: 5, msg: 'Uploading screenshots…' });
    try {
      const fd = new FormData();
      paths.forEach(p => fd.append('sample_paths', p));
      uploadedFiles.forEach(f => fd.append('files', f));
      const res = await fetch('/api/analyze-screenshots-stream', { method: 'POST', body: fd });
      if (!res.ok || !res.body) throw new Error('Stream failed');
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\n\n'); buffer = parts.pop() || '';
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith('data:')) continue;
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.type === 'progress') setProgress({ pct: ev.progress, msg: ev.message });
          else if (ev.type === 'complete') { setProgress({ pct: 100, msg: 'Done' }); setResult(ev.data); }
          else if (ev.type === 'error') throw new Error(ev.detail);
        }
      }
    } catch (e) { setError(e instanceof Error ? e.message : 'Error'); }
    finally { setLoading(false); }
  };

  useEffect(() => {
    if (autoRunSignal > 0) {
      const current = Array.from(selectedSamples);
      if (current.length > 0) run(current);
      else { const ig = samples.filter(s => s.category === 'real_instagram').map(s => s.path); if (ig.length > 0) run(ig); }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRunSignal]);

  useEffect(() => {
    if (!result || !cyRef.current) return;
    setSelectedMapNode(null);

    const bots = result.graph.nodes.filter(n => n.kind !== 'post' && n.is_flagged === 1);
    const posts = result.graph.nodes.filter(n => n.kind === 'post');
    const safes = result.graph.nodes.filter(n => n.kind !== 'post' && n.is_flagged !== 1);
    const nodeMap = new Map(result.graph.nodes.map(n => [n.id, n]));

    const elements: cytoscape.ElementDefinition[] = [];

    if (bots.length > 0) {
      elements.push({
        data: { id: 'sc_grp_bots', label: `Flagged / Coordinated (${bots.length})`, groupColor: '#f43f5e', isGroup: 1 },
      });
      const rBot = Math.max(88, 65 + bots.length * 4.5);
      bots.forEach((n, i) => {
        const ang = (2 * Math.PI * i) / Math.max(1, bots.length) - Math.PI / 2;
        elements.push({
          data: {
            id: n.id, parent: 'sc_grp_bots', label: n.label, kind: n.kind,
            flagged: 1, score: n.coordination_score, commentCount: n.comment_count ?? 1,
          },
          position: { x: -240 + Math.cos(ang) * rBot, y: Math.sin(ang) * rBot },
        });
      });
    }

    if (posts.length > 0) {
      elements.push({
        data: { id: 'sc_grp_posts', label: `Target Posts (${posts.length})`, groupColor: '#6366f1', isGroup: 1 },
      });
      posts.forEach((n, i) => {
        const yOff = (i - (posts.length - 1) / 2) * 85;
        elements.push({
          data: {
            id: n.id, parent: 'sc_grp_posts', label: n.label, kind: 'post',
            flagged: 0, score: n.coordination_score, commentCount: n.comment_count ?? 0,
          },
          position: { x: 40, y: yOff },
        });
      });
    }

    if (safes.length > 0) {
      elements.push({
        data: { id: 'sc_grp_safe', label: `Genuine Accounts (${safes.length})`, groupColor: '#0d9488', isGroup: 1 },
      });
      const cols = Math.min(4, Math.max(2, Math.ceil(Math.sqrt(safes.length))));
      safes.forEach((n, i) => {
        const col = i % cols;
        const row = Math.floor(i / cols);
        const rows = Math.ceil(safes.length / cols);
        elements.push({
          data: {
            id: n.id, parent: 'sc_grp_safe', label: n.label, kind: n.kind,
            flagged: 0, score: n.coordination_score, commentCount: n.comment_count ?? 1,
          },
          position: { x: 250 + col * 92, y: (row - (rows - 1) / 2) * 66 },
        });
      });
    }

    result.graph.edges.forEach((e, i) => {
      const s = nodeMap.get(e.source);
      const t = nodeMap.get(e.target);
      const isCoord = e.type === 'text_similarity' || e.type === 'co_burst';
      const touchesBot = Boolean((s && s.is_flagged === 1) || (t && t.is_flagged === 1));
      elements.push({
        data: {
          id: `e_${i}`, source: e.source, target: e.target, etype: e.type,
          signalEdge: isCoord || touchesBot ? 1 : 0,
        },
      });
    });

    const cy = cytoscape({
      container: cyRef.current, elements,
      layout: { name: 'preset', fit: true, padding: 38 },
      wheelSensitivity: 0.25,
      style: [
        {
          selector: 'node[isGroup = 1]',
          style: {
            shape: 'round-rectangle',
            'background-color': 'data(groupColor)',
            'background-opacity': 0.06,
            'border-width': 1.5,
            'border-color': 'data(groupColor)',
            'border-opacity': 0.45,
            padding: '24px',
            label: 'data(label)',
            'text-valign': 'top', 'text-halign': 'center', 'text-margin-y': -8,
            'font-size': 12, 'font-weight': 700, color: '#0f172a',
            'text-background-color': '#ffffff', 'text-background-opacity': 0.92,
            'text-background-padding': '3px', 'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'node[isGroup != 1]',
          style: {
            label: 'data(label)', color: '#0f172a', 'font-size': 10, 'font-weight': 700,
            'text-valign': 'top', 'text-margin-y': -6,
            'text-background-color': '#ffffff', 'text-background-opacity': 0.9, 'text-background-padding': '2px',
            'text-background-shape': 'roundrectangle',
            width: 22, height: 22, 'background-color': '#0d9488', 'border-width': 2, 'border-color': '#ffffff',
          },
        },
        { selector: 'node[flagged = 1]', style: { 'background-color': '#f43f5e', shape: 'round-rectangle', width: 26, height: 26 } },
        { selector: 'node[kind = "post"]', style: { 'background-color': '#6366f1', shape: 'diamond', width: 32, height: 32, 'font-size': 11 } },
        { selector: 'node:selected', style: { 'border-width': 3.5, 'border-color': '#0d9488', 'z-index': 999 } },
        { selector: 'edge', style: { width: 1.2, 'line-color': '#94a3b8', opacity: 0.35, 'curve-style': 'bezier' } },
        { selector: 'edge[etype = "text_similarity"], edge[etype = "co_burst"]', style: { width: 2.3, 'line-color': '#f97316', opacity: 0.88, 'line-style': 'dashed', 'line-dash-pattern': [5, 3] } },
      ],
    });

    cy.on('tap', 'node[isGroup != 1]', evt => {
      const ele = evt.target;
      setSelectedMapNode({
        label: ele.data('label'),
        kind: ele.data('kind'),
        flagged: ele.data('flagged'),
        score: Number(ele.data('score') || 0),
        commentCount: Number(ele.data('commentCount') || 0),
      });
    });
    cy.on('tap', evt => {
      if (evt.target === cy) setSelectedMapNode(null);
    });
    cyInstanceRef.current = cy;
    return () => { cy.destroy(); cyInstanceRef.current = null; };
  }, [result]);

  useEffect(() => {
    const cy = cyInstanceRef.current;
    if (!cy) return;
    const sel = cy.nodes(':selected').first();
    const hood = sel.nonempty() ? sel.closedNeighborhood() : cy.collection();
    const hasBots = cy.nodes('[flagged = 1]').length > 0;

    cy.nodes('[isGroup != 1]').forEach(ele => {
      const kind = ele.data('kind');
      const flagged = ele.data('flagged') === 1;
      let match = true;
      if (mapFilter === 'flagged') match = kind !== 'post' && flagged;
      else if (mapFilter === 'safe') match = kind !== 'post' && !flagged;
      else if (mapFilter === 'post') match = kind === 'post';

      const inHood = !selectedMapNode || hood.contains(ele);
      ele.style('opacity', match && inHood ? 1 : 0.12);
    });

    cy.edges().forEach(ele => {
      if (selectedMapNode && sel.nonempty()) {
        const direct = ele.source().id() === sel.id() || ele.target().id() === sel.id();
        const isCoord = ele.data('etype') === 'text_similarity' || ele.data('etype') === 'co_burst';
        ele.style('opacity', direct ? (isCoord ? 0.95 : 0.72) : 0.04);
      } else {
        const sOp = parseFloat(ele.source().style('opacity') as string);
        const tOp = parseFloat(ele.target().style('opacity') as string);
        if (sOp < 0.5 || tOp < 0.5) {
          ele.style('opacity', 0.03);
        } else if (!showAllMapEdges && hasBots && ele.data('signalEdge') !== 1) {
          ele.style('opacity', 0);
        } else {
          const isCoord = ele.data('etype') === 'text_similarity' || ele.data('etype') === 'co_burst';
          ele.style('opacity', isCoord ? 0.88 : 0.30);
        }
      }
    });
  }, [mapFilter, showAllMapEdges, selectedMapNode]);

  const handleSave = async () => {
    if (!result) return;
    const title = caseTitle.trim() || `Case: ${result.screenshots.map(s => s.filename).join(', ').slice(0, 48)}`;
    const res = await fetch('/api/cases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ title, analysis: result }) });
    if (res.ok) { setCaseTitle(''); setSaveNotice('Saved!'); loadCases(); }
  };

  return (
    <div className="space-y-4">
      <div className="rounded-xl tn-card p-5 space-y-4">
        <p className="text-xs tn-text-muted">
          Upload any social media screenshot — Instagram, Twitter/X, Facebook, WhatsApp, Snapchat, TikTok.
          TrapNet reads the text, identifies accounts, and builds a hidden bot network map.
        </p>

        {/* Upload zone */}
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <div
            onClick={() => fileInputRef.current?.click()}
            onDragOver={e => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={e => { e.preventDefault(); setDragOver(false); setUploadedFiles(Array.from(e.dataTransfer.files)); }}
            className={`lg:col-span-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition ${dragOver ? 'border-teal-500 bg-teal-500/10' : 'tn-subtle hover:border-teal-400'}`}>
            <input ref={fileInputRef} type="file" accept="image/*" multiple className="hidden"
              onChange={e => setUploadedFiles(Array.from(e.target.files || []))} />
            <UploadCloud className="mb-2 h-8 w-8 text-teal-500" />
            {uploadedFiles.length > 0
              ? <div className="text-xs"><div className="font-bold tn-text-main">{uploadedFiles.length} file(s) ready</div><div className="mt-1 tn-text-muted">{uploadedFiles.map(f => f.name).join(', ')}</div></div>
              : <div className="text-xs"><span className="font-semibold tn-text-main">Drop screenshots here</span> or <span className="underline text-teal-600 font-semibold">browse</span><div className="mt-1 tn-text-faint">Instagram · Twitter · Facebook · WhatsApp · Snapchat</div></div>
            }
          </div>

          <div className="lg:col-span-8 space-y-2">
            <div className="text-xs font-semibold tn-text-muted uppercase">Or pick a sample:</div>
            <div className="flex flex-wrap gap-2">
              {samples.map(s => {
                const active = selectedSamples.has(s.path);
                return (
                  <button key={s.path} type="button" onClick={() => onToggleSample(s.path)}
                    className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${active ? 'bg-teal-600 text-white' : 'tn-pill tn-text-main hover:border-teal-400'}`}>
                    {s.label}
                  </button>
                );
              })}
            </div>
            <div className="flex flex-wrap gap-2 pt-1">
              <button type="button" onClick={onSelectAllInstagram} className="rounded-lg tn-pill px-2.5 py-1.5 text-xs tn-text-main cursor-pointer hover:border-teal-400">
                <Sparkles className="inline h-3.5 w-3.5 mr-1 text-teal-600" />Select Real Instagram
              </button>
              <button type="button" onClick={onClear} className="rounded-lg tn-pill px-2.5 py-1.5 text-xs tn-text-muted cursor-pointer hover:text-rose-600">
                <Trash2 className="inline h-3.5 w-3.5 mr-1" />Clear
              </button>
              <button type="button" disabled={loading} onClick={() => run()}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50 cursor-pointer">
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                {loading ? 'Scanning…' : 'Scan Screenshots'}
              </button>
            </div>
          </div>
        </div>

        {progress && (
          <div className="space-y-1.5">
            <div className="text-xs tn-text-muted">{progress.msg}</div>
            <div className="h-2 overflow-hidden rounded-full bg-teal-100">
              <div className="h-full rounded-full bg-teal-500 transition-all" style={{ width: `${progress.pct}%` }} />
            </div>
          </div>
        )}
        {error && <div className="rounded-lg border border-rose-300 bg-rose-50 px-3 py-2 text-xs text-rose-700">{error}</div>}
      </div>

      {result && (
        <div className="space-y-4">
          {/* Summary KPIs */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            {[
              { label: 'Accounts found',  val: result.summary.accounts_extracted,  color: '#0d9488' },
              { label: 'Comments read',   val: result.summary.comments_extracted,  color: '#0d9488' },
              { label: 'Suspicious',      val: result.summary.suspicious_comments, color: '#e11d48' },
              { label: 'Flagged accounts',val: result.summary.flagged_accounts,    color: '#d97706' },
              { label: 'Bot rings',       val: result.summary.clusters_found,      color: '#6366f1' },
            ].map(({ label, val, color }) => (
              <div key={label} className="rounded-2xl tn-card p-4 text-center">
                <div className="text-3xl font-black tabular-nums" style={{ color }}>{val}</div>
                <div className="text-[11px] tn-text-faint mt-1">{label}</div>
              </div>
            ))}
          </div>

          {/* Plain-English summary */}
          <div className={`rounded-2xl border p-4 text-sm leading-relaxed ${
            result.summary.suspicious_comments > 0
              ? 'border-rose-200 bg-rose-50 text-rose-800'
              : 'border-emerald-200 bg-emerald-50 text-emerald-800'
          }`}>
            {result.summary.suspicious_comments > 0 ? (
              <>
                <strong>⚠ Suspicious activity detected.</strong>{' '}
                TrapNet found <strong>{result.summary.suspicious_comments}</strong> suspicious comment{result.summary.suspicious_comments !== 1 ? 's' : ''} from{' '}
                <strong>{result.summary.flagged_accounts}</strong> flagged account{result.summary.flagged_accounts !== 1 ? 's' : ''}, grouped into{' '}
                <strong>{result.summary.clusters_found}</strong> coordinated ring{result.summary.clusters_found !== 1 ? 's' : ''}.
                Scroll down to see which comments are flagged (red) and which are safe (green).
              </>
            ) : (
              <>
                <strong>✓ No suspicious activity found.</strong>{' '}
                All <strong>{result.summary.comments_extracted}</strong> comments extracted from this screenshot appear to be genuine human reactions.
              </>
            )}
          </div>

          {/* Annotated Screenshots — compact at-a-glance thumbnail grid + click-to-zoom */}
          {result.screenshots.some(sc => sc.preview_url) && (
            <div className="rounded-2xl tn-card p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="text-sm font-bold tn-text-main">
                    Annotated Screenshots ({result.screenshots.filter(sc => sc.preview_url).length})
                  </h3>
                  <p className="text-xs tn-text-muted mt-0.5">
                    At-a-glance grid — click any screenshot to zoom in full-size. Red box = suspicious bot · Green box = safe.
                  </p>
                </div>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {result.screenshots.filter(sc => sc.preview_url).map((sc, si) => {
                  const mine = result.extracted_comments.filter(c => c.screenshot_name === sc.filename);
                  const badN = mine.filter(c => c.is_suspicious === 1).length;
                  const goodN = mine.length - badN;
                  return (
                    <div
                      key={si}
                      onClick={() => setZoomShot({ previewUrl: sc.preview_url!, filename: sc.filename, layout: sc.layout_type })}
                      className="group cursor-pointer rounded-xl border border-[var(--border-card)] tn-subtle p-2.5 space-y-2 hover:border-teal-400 transition"
                    >
                      <div className="flex items-center justify-between gap-2 text-[11px]">
                        <span className="font-semibold tn-text-main truncate">{sc.filename}</span>
                        <div className="flex items-center gap-1 shrink-0">
                          {badN > 0 && <span className="rounded-full bg-rose-50 border border-rose-200 px-1.5 py-0.5 text-[10px] font-bold text-rose-600">{badN} bot</span>}
                          <span className="rounded-full bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 text-[10px] font-bold text-emerald-700">{goodN} safe</span>
                        </div>
                      </div>
                      <AnnotatedScreenshot
                        previewUrl={sc.preview_url!}
                        comments={result.extracted_comments}
                        screenshotName={sc.filename}
                        compact
                      />
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Fullscreen Lightbox for Annotated Screenshot */}
          {zoomShot && (
            <div
              onClick={() => setZoomShot(null)}
              className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-xs"
            >
              <div
                onClick={e => e.stopPropagation()}
                className="relative max-h-[92vh] max-w-3xl w-full overflow-auto rounded-2xl tn-card p-4 shadow-2xl space-y-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="text-sm font-bold tn-text-main">
                    {zoomShot.filename} <span className="text-xs font-normal tn-text-muted">({zoomShot.layout})</span>
                  </div>
                  <button type="button" onClick={() => setZoomShot(null)} className="rounded-lg p-1.5 tn-pill tn-text-main cursor-pointer">
                    <X className="h-4 w-4" />
                  </button>
                </div>
                <AnnotatedScreenshot
                  previewUrl={zoomShot.previewUrl}
                  comments={result.extracted_comments}
                  screenshotName={zoomShot.filename}
                />
              </div>
            </div>
          )}

          {/* Proper Organized Hidden Bot Network Map */}
          <div className="rounded-2xl tn-card p-5 space-y-3">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold tn-text-main">Hidden Bot Network Map</h3>
                <p className="mt-0.5 text-xs tn-text-muted">
                  Flagged bots are grouped on the left, attacked posts in the center spine, and genuine accounts on the right. Click any node to isolate its connections.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {(['all', 'flagged', 'safe', 'post'] as const).map(f => (
                  <button key={f} type="button" onClick={() => { setMapFilter(f); setSelectedMapNode(null); }}
                    className={`rounded-full px-2.5 py-1 text-[11px] font-semibold cursor-pointer ${mapFilter === f ? 'bg-teal-600 text-white' : 'tn-pill tn-text-muted'}`}>
                    {f === 'all' ? 'All' : f === 'flagged' ? 'Flagged Bots' : f === 'safe' ? 'Genuine' : 'Posts'}
                  </button>
                ))}
                <button type="button" onClick={() => setShowAllMapEdges(s => !s)}
                  className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold cursor-pointer ${showAllMapEdges ? 'bg-slate-700 text-white' : 'tn-pill tn-text-muted'}`}>
                  {showAllMapEdges ? <Eye className="h-3 w-3" /> : <EyeOff className="h-3 w-3" />}
                  {showAllMapEdges ? 'All links' : 'Clean links'}
                </button>
                <button type="button" onClick={() => { const c = cyInstanceRef.current; if (c) c.zoom(c.zoom() * 1.25); }}
                  className="rounded-lg p-1.5 tn-pill tn-text-main cursor-pointer" title="Zoom in"><ZoomIn className="h-3.5 w-3.5" /></button>
                <button type="button" onClick={() => { const c = cyInstanceRef.current; if (c) c.zoom(c.zoom() * 0.8); }}
                  className="rounded-lg p-1.5 tn-pill tn-text-main cursor-pointer" title="Zoom out"><ZoomOut className="h-3.5 w-3.5" /></button>
                <button type="button" onClick={() => { setMapFilter('all'); setSelectedMapNode(null); cyInstanceRef.current?.nodes().unselect(); cyInstanceRef.current?.fit(undefined, 36); }}
                  className="inline-flex items-center gap-1 rounded-lg tn-pill px-2.5 py-1.5 text-xs font-medium tn-text-main cursor-pointer">
                  <Maximize2 className="h-3.5 w-3.5" /> Fit
                </button>
              </div>
            </div>

            {selectedMapNode && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-teal-200 bg-teal-50 px-3.5 py-2 text-xs text-teal-900">
                <div>
                  Selected: <strong className="font-mono">{selectedMapNode.label}</strong> ·{' '}
                  {selectedMapNode.kind === 'post' ? 'Target Post Node' : selectedMapNode.flagged ? `Suspicious Bot (${Math.round(selectedMapNode.score * 100)}% risk)` : `Genuine Account (${Math.round(selectedMapNode.score * 100)}% risk)`} ·{' '}
                  {selectedMapNode.commentCount} comment(s)
                </div>
                <button type="button" onClick={() => { setSelectedMapNode(null); cyInstanceRef.current?.nodes().unselect(); }}
                  className="font-bold text-teal-700 hover:underline cursor-pointer">Clear isolation</button>
              </div>
            )}

            <div className="flex flex-wrap gap-4 text-[11px]">
              {[
                { color: '#f43f5e', shape: 'rounded-sm',   label: 'Suspicious / bot account' },
                { color: '#0d9488', shape: 'rounded-full', label: 'Genuine / safe account' },
                { color: '#6366f1', shape: 'rotate-45',    label: 'Target post node' },
                { color: '#f97316', shape: 'rounded',      label: 'Coordinated link (dashed)' },
              ].map(({ color, shape, label }) => (
                <span key={label} className="flex items-center gap-1.5 tn-text-muted">
                  <span className={`inline-block h-3 w-3 ${shape}`} style={{ backgroundColor: color }} />
                  {label}
                </span>
              ))}
            </div>
            <div ref={cyRef} className="h-[440px] w-full rounded-xl tn-subtle" />
          </div>

          <ImageForensicsCard
            forensics={result.forensics}
            stats={{
              suspiciousComments: result.summary.suspicious_comments,
              flaggedAccounts: result.summary.flagged_accounts,
              clusters: result.summary.clusters_found,
              bridges: result.bridges.length,
            }}
          />

          {/* Comments table */}
          <div className="rounded-xl tn-card p-5">
            <h3 className="mb-1 text-sm font-bold tn-text-main">Every comment — labelled safe or suspicious</h3>
            <p className="mb-3 text-xs tn-text-muted">
              Each row shows what was read from the screenshot.
              <span className="inline-flex items-center gap-1 ml-2 rounded-full bg-rose-50 border border-rose-200 px-2 py-0.5 text-[10px] font-bold text-rose-600">⚠ Suspicious</span> means TrapNet flagged it as likely bot-generated.
              <span className="inline-flex items-center gap-1 ml-1.5 rounded-full bg-emerald-50 border border-emerald-200 px-2 py-0.5 text-[10px] font-bold text-emerald-700">✓ Safe</span> means it looks like a real human comment.
            </p>
            <div className="max-h-80 overflow-auto rounded-xl tn-subtle">
              {result.extracted_comments.length === 0 ? (
                <div className="p-6 text-center text-xs tn-text-faint">No comments extracted.</div>
              ) : (
                <div className="divide-y divide-[var(--border-card)]">
                  {result.extracted_comments.map((c, i) => (
                    <div key={i} className={`flex items-start gap-3 px-4 py-3 ${c.is_suspicious ? 'bg-rose-50/60' : ''}`}>
                      {/* Status dot */}
                      <span className={`mt-1 h-2 w-2 shrink-0 rounded-full ${c.is_suspicious ? 'bg-rose-500' : 'bg-emerald-500'}`} />
                      <div className="flex-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2 mb-0.5">
                          <span className="text-xs font-bold text-teal-700">{c.handle}</span>
                          <span className="text-[10px] tn-text-faint">{c.rel_time || '—'}</span>
                          {/* Score pill */}
                          <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold border ${
                            c.is_suspicious
                              ? 'bg-rose-50 text-rose-600 border-rose-200'
                              : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                          }`}>
                            {c.is_suspicious ? '⚠ Suspicious' : '✓ Safe'} {Math.round(c.suspicious_score * 100)}%
                          </span>
                        </div>
                        <p className="text-xs tn-text-main leading-snug">{c.text || <span className="tn-text-faint italic">No text extracted</span>}</p>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Save + export */}
          <div className="flex flex-wrap items-center gap-3 rounded-xl tn-card p-4">
            <input type="text" value={caseTitle} onChange={e => setCaseTitle(e.target.value)}
              placeholder="Case name (optional)…"
              className="flex-1 min-w-[200px] rounded-lg px-3 py-2 tn-subtle tn-text-main text-xs" />
            <button type="button" onClick={handleSave} className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white cursor-pointer hover:bg-teal-700">
              <BookmarkPlus className="h-3.5 w-3.5" /> Save Case
            </button>
            <button type="button" onClick={() => { const b=new Blob([JSON.stringify(result,null,2)],{type:'application/json'}); const u=URL.createObjectURL(b); const a=document.createElement('a'); a.href=u; a.download=`case_${Date.now()}.json`; a.click(); URL.revokeObjectURL(u); }}
              className="inline-flex items-center gap-1.5 rounded-lg tn-pill px-4 py-2 text-xs font-semibold tn-text-main cursor-pointer">
              <Download className="h-3.5 w-3.5" /> Export JSON
            </button>
            {saveNotice && <span className="text-xs text-emerald-600 font-semibold">{saveNotice}</span>}
          </div>

          {savedCases.length > 0 && (
            <div className="rounded-xl tn-card p-4">
              <div className="flex items-center gap-2 mb-2 text-xs font-semibold tn-text-muted">
                <FolderOpen className="h-3.5 w-3.5" /> Saved Cases
              </div>
              <div className="flex flex-wrap gap-2">
                {savedCases.map(sc => (
                  <div key={sc.case_id} className="inline-flex items-center rounded-lg tn-pill px-2.5 py-1.5 text-xs gap-1.5">
                    <button type="button" onClick={async () => { const r = await fetch(`/api/cases/${sc.case_id}`); if(r.ok){const d=await r.json(); setResult(d.analysis);} }}
                      className="font-semibold tn-text-main hover:underline cursor-pointer">
                      {sc.title} <span className="text-rose-500">({sc.flagged_accounts} flagged)</span>
                    </button>
                    <button type="button" onClick={async () => { await fetch(`/api/cases/${sc.case_id}`,{method:'DELETE'}); loadCases(); }}
                      className="tn-text-faint hover:text-rose-500 cursor-pointer text-base leading-none">×</button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};

// ═══════════════════════════════════════════════════════════════════════════════
// ── Annotated Screenshot ─────────────────────────────────────────────────────
const AnnotatedScreenshot: React.FC<{
  previewUrl: string;
  comments: ScreenshotAnalysisResult['extracted_comments'];
  screenshotName: string;
  compact?: boolean;
}> = ({ previewUrl, comments, screenshotName, compact }) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    if (!previewUrl || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const displayW = Math.min(720, img.naturalWidth);
      const scale    = displayW / img.naturalWidth;
      const displayH = img.naturalHeight * scale;
      canvas.width  = displayW;
      canvas.height = displayH;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(img, 0, 0, displayW, displayH);

      const mine = comments.filter(c =>
        c.screenshot_name === screenshotName || screenshotName === ''
      );

      mine.forEach(c => {
        if (!c.bbox || c.bbox.length < 4) return;
        const [bx1, by1, bx2, by2] = c.bbox.map(v => v * scale);
        const rw = bx2 - bx1;
        const rh = by2 - by1;
        const score = Math.round(c.suspicious_score * 100);
        const isBot = c.is_suspicious === 1;
        const rectColor   = isBot ? '#ef4444' : '#10b981';
        const fillColor   = isBot ? 'rgba(239,68,68,0.10)' : 'rgba(16,185,129,0.07)';
        const badgeText   = isBot ? `⚠ ${score}%` : `✓ ${score}%`;

        // Filled + stroked rectangle
        ctx.lineWidth   = 2.5;
        ctx.strokeStyle = rectColor;
        ctx.fillStyle   = fillColor;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(bx1, by1, rw, rh, 4);
        else { ctx.rect(bx1, by1, rw, rh); }
        ctx.fill();
        ctx.stroke();

        // Badge pill above the rectangle
        ctx.font = 'bold 11px -apple-system, system-ui, sans-serif';
        const tw   = ctx.measureText(badgeText).width;
        const padX = 7, padY = 4;
        const bw   = tw + padX * 2;
        const bh   = 18;
        const badgeX = Math.max(0, bx1);
        const badgeY = Math.max(0, by1 - bh - 3);

        ctx.fillStyle = rectColor;
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(badgeX, badgeY, bw, bh, 4);
        else { ctx.rect(badgeX, badgeY, bw, bh); }
        ctx.fill();

        ctx.fillStyle = '#ffffff';
        ctx.fillText(badgeText, badgeX + padX, badgeY + bh - padY);
      });
      setLoaded(true);
    };
    img.onerror = () => setLoaded(true);
    img.src = previewUrl;
  }, [previewUrl, comments, screenshotName]);

  return (
    <div className="rounded-xl overflow-hidden border border-[var(--border-card)]">
      {!loaded && (
        <div className="h-48 flex items-center justify-center text-xs tn-text-faint tn-subtle">
          Rendering…
        </div>
      )}
      <canvas
        ref={canvasRef}
        className={compact ? 'max-h-56 w-auto max-w-full mx-auto block' : 'w-full max-h-[78vh] object-contain mx-auto block'}
        style={{ display: loaded ? 'block' : 'none' }}
      />
    </div>
  );
};

// MAIN INVESTIGATE TAB
// ═══════════════════════════════════════════════════════════════════════════════
export const InvestigateTab: React.FC<Props> = (props) => {
  const [sub, setSub] = useState<SubTab>('profile');
  const active = SUB_TABS.find(t => t.id === sub)!;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="rounded-xl tn-card p-5">
        <h2 className="text-lg font-extrabold tn-text-main">Investigate</h2>
        <p className="mt-1 text-sm tn-text-muted">
          Check whether a social profile, email, or screenshot is suspicious — pick what you have.
        </p>

        {/* Sub-nav */}
        <div className="mt-4 flex flex-wrap gap-2">
          {SUB_TABS.map(t => {
            const Icon = t.icon;
            const isActive = sub === t.id;
            return (
              <button key={t.id} type="button" onClick={() => setSub(t.id)}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2.5 text-sm font-semibold transition cursor-pointer ${
                  isActive
                    ? 'bg-teal-600 text-white shadow-sm'
                    : 'tn-pill tn-text-muted hover:bg-teal-500/10'
                }`}>
                <Icon className="h-4 w-4" />
                {t.label}
              </button>
            );
          })}
        </div>

        {/* Hint for active sub-tab */}
        <p className="mt-2 text-xs tn-text-faint">{active.hint}</p>
      </div>

      {/* Panel */}
      {sub === 'profile'    && <ProfilePanel />}
      {sub === 'email'      && <EmailPanel />}
      {sub === 'screenshot' && (
        <ScreenshotPanel
          samples={props.samples}
          selectedSamples={props.selectedSamples}
          onToggleSample={props.onToggleSample}
          onSelectAllInstagram={props.onSelectAllInstagram}
          onClear={props.onClear}
          autoRunSignal={props.autoRunSignal}
        />
      )}
    </div>
  );
};
