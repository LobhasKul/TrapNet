import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  Download,
  Globe,
  Link2,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
  UserCheck,
} from 'lucide-react';
import type { ProfileAnalysisResult } from '../types';

interface Preset {
  label: string;
  url: string;
  tag: string;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export const ProfileAnalyzerTab: React.FC = () => {
  const [url, setUrl] = useState('https://instagram.com/zoenair');
  const [followers, setFollowers] = useState('');
  const [following, setFollowing] = useState('');
  const [postsCount, setPostsCount] = useState('');
  const [bio, setBio] = useState('');
  const [contentsText, setContentsText] = useState('');
  const [files, setFiles] = useState<File[]>([]);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [showSupplement, setShowSupplement] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<ProfileAnalysisResult | null>(null);

  useEffect(() => {
    fetch('/api/profile-presets')
      .then((r) => r.json())
      .then((d) => setPresets(d.presets || []))
      .catch(() => {});
  }, []);

  const runAnalysis = async (overrideUrl?: string) => {
    const targetUrl = (overrideUrl ?? url).trim();
    if (!targetUrl) {
      setError('Enter any social media profile link (Instagram, X/Twitter, Facebook, TikTok, Snapchat, GitHub, etc.).');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('url', targetUrl);
      fd.append('followers', followers);
      fd.append('following', following);
      fd.append('posts_count', postsCount);
      fd.append('bio', bio);
      fd.append('contents_text', contentsText);
      files.forEach((f) => fd.append('files', f));

      const res = await fetch('/api/analyze-profile', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Profile analysis failed');
      setReport(data);
      if (data.access_notice) {
        setShowSupplement(true);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      setLoading(false);
    }
  };

  const handleExportReport = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const u = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = u;
    a.download = `trapnet_profile_${report.handle.replace('@', '')}.json`;
    a.click();
    URL.revokeObjectURL(u);
  };

  const safetyColor = (s: ProfileAnalysisResult['verdict']['safety']) => {
    if (s === 'SAFE') return 'bg-emerald-500/15 text-emerald-600 border-emerald-500/35';
    if (s === 'CAUTION') return 'bg-amber-500/15 text-amber-600 border-amber-500/35';
    if (s === 'UNSAFE') return 'bg-rose-500/15 text-rose-500 border-rose-500/35';
    return 'tn-pill tn-text-muted';
  };

  return (
    <div className="space-y-5">
      <div className="rounded-xl p-5 tn-card space-y-4">
        <div>
          <h2 className="text-base font-bold tn-text-main">
            Social Media Profile Link Intelligence &amp; Safety Report
          </h2>
          <p className="text-xs tn-text-muted">
            Paste any social profile URL — live public profiles on <strong>Instagram, Threads, YouTube, GitHub, Bluesky, and Mastodon</strong> are fetched automatically (followers, following, posts, bio &amp; avatar); for login-gated platforms (LinkedIn, Facebook, X/Twitter, TikTok, Snapchat, or private Instagram), attach a screenshot or enter observed stats below for a complete Bot/AI/Real-Person report.
          </p>
        </div>

        {/* Presets */}
        {presets.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tn-text-muted">Quick Test Links:</span>
            {presets.map((p) => (
              <button
                key={p.url}
                type="button"
                onClick={() => {
                  setUrl(p.url);
                  setFollowers('');
                  setFollowing('');
                  setPostsCount('');
                  setBio('');
                  setContentsText('');
                  setFiles([]);
                  runAnalysis(p.url);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium tn-pill tn-text-main hover:border-teal-500/60 cursor-pointer"
              >
                <span>{p.label}</span>
                <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-[10px] font-bold" style={{ color: 'var(--accent)' }}>
                  {p.tag}
                </span>
              </button>
            ))}
          </div>
        )}

        {/* URL Bar */}
        <div className="flex flex-wrap gap-2.5">
          <div className="relative flex-1 min-w-[260px]">
            <Link2 className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 tn-text-muted" />
            <input
              type="text"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  runAnalysis();
                }
              }}
              placeholder="https://www.instagram.com/username  |  https://youtube.com/@channel  |  https://linkedin.com/in/slug  |  https://github.com/user"
              className="w-full rounded-lg py-2 pl-9 pr-3 text-xs tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
            />
          </div>
          <button
            type="button"
            disabled={loading}
            onClick={() => runAnalysis()}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Globe className="h-4 w-4" />}
            {loading ? 'Analyzing Profile...' : 'Generate Detailed Report'}
          </button>
        </div>

        {/* Optional Screenshot + Stats/Content Supplement (for login-gated external profiles) */}
        <details
          open={showSupplement}
          onToggle={(e) => setShowSupplement((e.target as HTMLDetailsElement).open)}
          className="rounded-xl p-3.5 tn-subtle"
        >
          <summary className="cursor-pointer text-xs font-semibold tn-text-main">
            Optional: Attach Profile/Post Screenshot or Enter Observed Followers, Connections &amp; Content (helpful for login-gated LinkedIn/Instagram/Facebook links)
          </summary>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-4">
            <label className="text-xs tn-text-muted">
              Followers / Connections
              <input
                type="text"
                value={followers}
                onChange={(e) => setFollowers(e.target.value)}
                placeholder="e.g. 1250"
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main"
              />
            </label>
            <label className="text-xs tn-text-muted">
              Following
              <input
                type="text"
                value={following}
                onChange={(e) => setFollowing(e.target.value)}
                placeholder="e.g. 1800"
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main"
              />
            </label>
            <label className="text-xs tn-text-muted">
              Posts / Repos Count
              <input
                type="text"
                value={postsCount}
                onChange={(e) => setPostsCount(e.target.value)}
                placeholder="e.g. 24"
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main"
              />
            </label>
            <label className="text-xs tn-text-muted">
              Attach Screenshot(s)
              <div className="mt-1 flex items-center gap-2">
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold tn-pill tn-text-main">
                  <UploadCloud className="h-3.5 w-3.5 text-teal-600" />
                  {files.length ? `${files.length} file(s)` : 'Choose Image'}
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={(e) => setFiles(Array.from(e.target.files || []))}
                  />
                </label>
              </div>
            </label>
          </div>
          <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
            <label className="text-xs tn-text-muted">
              Profile Bio / Headline
              <input
                type="text"
                value={bio}
                onChange={(e) => setBio(e.target.value)}
                placeholder="Observed bio or LinkedIn headline..."
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main"
              />
            </label>
            <label className="text-xs tn-text-muted">
              Sample Posts / Comments (one per line)
              <textarea
                rows={2}
                value={contentsText}
                onChange={(e) => setContentsText(e.target.value)}
                placeholder="Paste recent comments or captions..."
                className="mt-1 w-full rounded-lg px-2.5 py-1.5 tn-card tn-text-main"
              />
            </label>
          </div>
        </details>

        {error && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-500">
            {error}
          </div>
        )}
      </div>

      {report && (
        <div className="space-y-5">
          {report.access_notice && (
            <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-xs text-amber-700">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <div>
                <div className="font-bold">Platform Access Notice ({report.data_source})</div>
                <div className="mt-0.5">{report.access_notice}</div>
              </div>
            </div>
          )}

          {/* Profile Header + Verdicts */}
          <div className="rounded-xl p-5 tn-card">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3.5">
                {report.avatar_url ? (
                  <img
                    src={report.avatar_url}
                    alt={report.handle}
                    className="h-16 w-16 rounded-full border-2 border-teal-500 object-cover"
                  />
                ) : (
                  <div className="grid h-16 w-16 place-items-center rounded-full tn-pill text-lg font-bold tn-text-main">
                    {report.handle.slice(1, 3).toUpperCase()}
                  </div>
                )}
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-lg font-extrabold tn-text-main">{report.display_name}</h3>
                    <span className="rounded-md px-2 py-0.5 font-mono text-xs tn-pill" style={{ color: 'var(--accent)' }}>
                      {report.handle}
                    </span>
                    <span className="rounded-md px-2 py-0.5 text-[11px] font-semibold uppercase tn-pill tn-text-muted">
                      {report.platform}
                    </span>
                  </div>
                  <p className="mt-1 text-xs tn-text-muted">{report.bio || 'No bio available'}</p>
                  {report.join_date && (
                    <div className="mt-1 text-[11px] tn-text-faint">Joined: {report.join_date}</div>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <div className={`rounded-xl border px-3.5 py-2 text-center ${safetyColor(report.verdict.safety)}`}>
                  <div className="text-[10px] font-semibold uppercase">Safety / Quality</div>
                  <div className="text-sm font-extrabold">
                    {report.verdict.safety} &middot; {report.verdict.quality}
                  </div>
                </div>
                <div className="rounded-xl px-3.5 py-2 text-center tn-subtle">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Classification</div>
                  <div className="inline-flex items-center gap-1 text-sm font-extrabold tn-text-main">
                    {report.verdict.identity_type.includes('REAL') ? (
                      <UserCheck className="h-4 w-4 text-emerald-600" />
                    ) : (
                      <Bot className="h-4 w-4 text-rose-500" />
                    )}
                    {report.verdict.identity_type}
                  </div>
                </div>
                <div className="rounded-xl px-3.5 py-2 text-center tn-subtle">
                  <div className="text-[10px] font-semibold uppercase tn-text-muted">Risk Score</div>
                  <div className="text-sm font-extrabold text-rose-500">
                    {pct(report.verdict.risk_score)}
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleExportReport}
                  className="inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold tn-pill tn-text-main hover:opacity-85 cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export Report
                </button>
              </div>
            </div>
          </div>

          {/* Followers / Following / Content KPIs */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">Followers</div>
              <div className="mt-1 text-2xl font-extrabold tn-text-main">
                {report.stats.followers.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">Following</div>
              <div className="mt-1 text-2xl font-extrabold tn-text-main">
                {report.stats.following.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">Follower/Following Ratio</div>
              <div className="mt-1 text-2xl font-extrabold" style={{ color: 'var(--accent)' }}>
                {report.stats.follower_following_ratio}x
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">Posts Checked</div>
              <div className="mt-1 text-2xl font-extrabold tn-text-main">
                {report.stats.posts_count.toLocaleString()}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">Content Repetition</div>
              <div className="mt-1 text-2xl font-extrabold text-amber-500">
                {pct(report.content_analysis.repetition_score)}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-card">
              <div className="text-[11px] uppercase tn-text-muted">AI / Template Score</div>
              <div className="mt-1 text-2xl font-extrabold text-indigo-500">
                {pct(report.content_analysis.ai_pattern_score)}
              </div>
            </div>
          </div>

          {/* Detailed Findings & Impersonation */}
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-xl p-5 tn-card space-y-3">
              <h3 className="text-sm font-bold tn-text-main">Forensic Findings &amp; Signals</h3>
              <ul className="space-y-2 text-xs">
                {report.findings.map((f, idx) => (
                  <li key={idx} className="flex items-start gap-2 rounded-lg p-2.5 tn-subtle tn-text-main">
                    {report.verdict.safety === 'SAFE' ? (
                      <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
                    ) : (
                      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-500" />
                    )}
                    <span>{f}</span>
                  </li>
                ))}
              </ul>
              {report.impersonation_match && (
                <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs">
                  <div className="font-bold text-amber-700">Impersonation Alert</div>
                  <div className="mt-1 tn-text-main">
                    Matches target <strong>{report.impersonation_match.target_handle}</strong> (
                    {report.impersonation_match.target_followers.toLocaleString()} followers) — Handle Sim{' '}
                    {pct(report.impersonation_match.handle_similarity)}, Avatar Sim{' '}
                    {pct(report.impersonation_match.avatar_similarity)}.
                  </div>
                </div>
              )}
            </div>

            <div className="rounded-xl p-5 tn-card">
              <h3 className="mb-3 text-sm font-bold tn-text-main">
                Checked Content Audit ({report.content_analysis.content_count} items)
              </h3>
              {report.content_analysis.items.length === 0 ? (
                <p className="text-xs tn-text-muted">
                  No posts or comments were returned for this profile yet. Attach a post screenshot or paste sample comments above to audit content.
                </p>
              ) : (
                <div className="max-h-72 overflow-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 tn-card tn-text-muted">
                      <tr className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                        <th className="py-2 pr-2">Content</th>
                        <th className="py-2 pr-2">Bot Score</th>
                        <th className="py-2">Verdict</th>
                      </tr>
                    </thead>
                    <tbody>
                      {report.content_analysis.items.map((it, idx) => (
                        <tr key={idx} className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                          <td className="py-2 pr-2 tn-text-main">{it.text}</td>
                          <td className="py-2 pr-2 font-mono font-semibold">{pct(it.bot_score)}</td>
                          <td className="py-2">
                            {it.flagged ? (
                              <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-500">
                                FLAGGED
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-600">
                                <CheckCircle2 className="h-3 w-3" /> CLEAN
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
