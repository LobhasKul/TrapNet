import React, { useEffect, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import {
  BookmarkPlus,
  Download,
  FolderOpen,
  Loader2,
  Play,
  Sparkles,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import type { SampleItem, ScreenshotAnalysisResult } from '../types';

interface Props {
  samples: SampleItem[];
  selectedSamples: Set<string>;
  isDark: boolean;
  onToggleSample: (path: string) => void;
  onSelectAllInstagram: () => void;
  onClear: () => void;
  autoRunSignal: number;
}

interface SavedCaseMeta {
  case_id: string;
  title: string;
  created_at: string;
  screenshots_count: number;
  accounts_extracted: number;
  suspicious_comments: number;
  flagged_accounts: number;
  clusters_found: number;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

const AnnotatedScreenshotCard: React.FC<{
  sc: ScreenshotAnalysisResult['screenshots'][number];
  comments: ScreenshotAnalysisResult['extracted_comments'];
}> = ({ sc, comments }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (!sc.preview_url || !canvasRef.current) return;
    const cvs = canvasRef.current;
    const img = new Image();
    img.onload = () => {
      cvs.width = img.naturalWidth;
      cvs.height = img.naturalHeight;
      const ctx = cvs.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      for (const c of comments) {
        if (!c.bbox || c.bbox.length !== 4) continue;
        const [x1, y1, x2, y2] = c.bbox;
        ctx.lineWidth = Math.max(2, Math.round(cvs.width / 210));
        ctx.strokeStyle = c.is_suspicious ? '#f43f5e' : '#10b981';
        ctx.fillStyle = c.is_suspicious ? 'rgba(244, 63, 94, 0.16)' : 'rgba(16, 185, 129, 0.08)';
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      }
    };
    img.src = sc.preview_url;
  }, [sc, comments]);

  return (
    <div className="overflow-hidden rounded-xl tn-subtle">
      <canvas ref={canvasRef} className="block h-auto w-full" />
      <div className="border-t px-3 py-2 text-xs tn-text-muted" style={{ borderColor: 'var(--border-card)' }}>
        <span className="font-semibold tn-text-main">{sc.filename}</span> &middot; {sc.layout_type} &middot;{' '}
        {sc.post_author || sc.profile?.handle || 'N/A'}
      </div>
    </div>
  );
};

export const ScreenshotLabTab: React.FC<Props> = ({
  samples,
  selectedSamples,
  isDark,
  onToggleSample,
  onSelectAllInstagram,
  onClear,
  autoRunSignal,
}) => {
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState<{ pct: number; msg: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ScreenshotAnalysisResult | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const [savedCases, setSavedCases] = useState<SavedCaseMeta[]>([]);
  const [caseTitle, setCaseTitle] = useState('');
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cyRef = useRef<HTMLDivElement | null>(null);

  const loadCases = () => {
    fetch('/api/cases')
      .then((r) => r.json())
      .then((d) => setSavedCases(d.cases || []))
      .catch(() => {});
  };

  useEffect(() => {
    loadCases();
  }, []);

  const runAnalysis = async (overridePaths?: string[]) => {
    const paths = overridePaths ?? Array.from(selectedSamples);
    if (paths.length === 0 && uploadedFiles.length === 0) {
      setError('Select at least one curated sample or drop/upload screenshot files.');
      return;
    }
    setError(null);
    setSaveNotice(null);
    setLoading(true);
    setProgress({ pct: 5, msg: 'Uploading & staging screenshots...' });
    try {
      const fd = new FormData();
      paths.forEach((p) => fd.append('sample_paths', p));
      uploadedFiles.forEach((f) => fd.append('files', f));

      const res = await fetch('/api/analyze-screenshots-stream', { method: 'POST', body: fd });
      if (!res.ok || !res.body) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Analysis stream failed');
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split('\n\n');
        buffer = parts.pop() || '';
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith('data:')) continue;
          const ev = JSON.parse(line.slice(5).trim());
          if (ev.type === 'progress') {
            setProgress({ pct: ev.progress || 10, msg: ev.message || 'Processing...' });
          } else if (ev.type === 'complete') {
            setProgress({ pct: 100, msg: 'Reconstruction complete' });
            setResult(ev.data);
          } else if (ev.type === 'error') {
            throw new Error(ev.detail || 'Pipeline error');
          }
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (autoRunSignal > 0) {
      const current = Array.from(selectedSamples);
      if (current.length > 0) {
        runAnalysis(current);
      } else {
        const igPaths = samples.filter((s) => s.category === 'real_instagram').map((s) => s.path);
        if (igPaths.length > 0) runAnalysis(igPaths);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [autoRunSignal]);

  useEffect(() => {
    if (!result || !cyRef.current) return;
    const elements: cytoscape.ElementDefinition[] = [
      ...result.graph.nodes.map((n) => ({
        data: { id: n.id, label: n.label, kind: n.kind, flagged: n.is_flagged },
      })),
      ...result.graph.edges.map((e, i) => ({
        data: { id: `e_${i}`, source: e.source, target: e.target, etype: e.type },
      })),
    ];

    const cy = cytoscape({
      container: cyRef.current,
      elements,
      layout: {
        name: 'cose',
        animate: false,
        nodeRepulsion: () => 14000,
        idealEdgeLength: () => 105,
        padding: 28,
      },
      style: [
        {
          selector: 'node',
          style: {
            label: 'data(label)',
            color: isDark ? '#ecfdf9' : '#0c2326',
            'font-size': 10,
            'font-weight': 600,
            'text-valign': 'top',
            'text-margin-y': -6,
            'text-background-color': isDark ? '#0a1214' : '#f7fbfa',
            'text-background-opacity': 0.85,
            'text-background-padding': '2px',
            width: 22,
            height: 22,
            'background-color': '#0d9488',
            'border-width': 2,
            'border-color': isDark ? '#080d0e' : '#ffffff',
          },
        },
        {
          selector: 'node[flagged = 1]',
          style: { 'background-color': '#f43f5e', width: 26, height: 26 },
        },
        {
          selector: 'node[kind = "post"]',
          style: { 'background-color': '#6366f1', shape: 'round-rectangle', width: 28, height: 24 },
        },
        {
          selector: 'edge',
          style: {
            width: 1.5,
            'line-color': isDark ? '#476366' : '#94a3b8',
            opacity: 0.45,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[etype = "text_similarity"], edge[etype = "co_burst"], edge[etype = "avatar_reuse"]',
          style: { width: 2.2, 'line-color': '#f97316', opacity: 0.85 },
        },
      ],
    });
    return () => cy.destroy();
  }, [result, isDark]);

  const handleSaveCase = async () => {
    if (!result) return;
    const title =
      caseTitle.trim() ||
      `Case: ${result.screenshots.map((s) => s.filename).join(', ').slice(0, 48)}`;
    const res = await fetch('/api/cases', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, analysis: result }),
    });
    if (res.ok) {
      setCaseTitle('');
      setSaveNotice('Saved to SQLite case workspace.');
      loadCases();
    }
  };

  const handleLoadCase = async (caseId: string) => {
    const res = await fetch(`/api/cases/${caseId}`);
    if (res.ok) {
      const data = await res.json();
      setResult(data.analysis);
      setSaveNotice(`Loaded saved case "${data.title}"`);
    }
  };

  const handleDeleteCase = async (caseId: string) => {
    await fetch(`/api/cases/${caseId}`, { method: 'DELETE' });
    loadCases();
  };

  const handleExportCaseJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `trapnet_case_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportCommentsCsv = () => {
    if (!result) return;
    const header = 'screenshot,handle,text,rel_time,target_post,suspicious_score,is_suspicious\n';
    const rows = result.extracted_comments
      .map(
        (c) =>
          `"${c.screenshot_name}","${c.handle}","${c.text.replace(/"/g, '""')}","${c.rel_time}","${c.target_post}",${c.suspicious_score},${c.is_suspicious}`
      )
      .join('\n');
    const blob = new Blob([header + rows], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `trapnet_comments_${Date.now()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <div className="rounded-xl p-5 tn-card">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold tn-text-main">
              Live Screenshot-to-Graph Reconstruction
            </h2>
            <p className="text-xs tn-text-muted">
              Upload screenshots from any platform (X/Twitter, Instagram, TikTok, Facebook, WhatsApp, Snapchat, YouTube, Reddit, LinkedIn, or TrapNet) or select curated samples.
            </p>
          </div>
          {savedCases.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="inline-flex items-center gap-1 text-[11px] font-semibold tn-text-muted">
                <FolderOpen className="h-3.5 w-3.5" /> Saved Cases:
              </span>
              {savedCases.slice(0, 4).map((sc) => (
                <div key={sc.case_id} className="inline-flex items-center rounded-lg tn-pill px-2 py-1 text-[11px]">
                  <button
                    type="button"
                    onClick={() => handleLoadCase(sc.case_id)}
                    className="font-semibold tn-text-main hover:underline cursor-pointer"
                  >
                    {sc.title} ({sc.flagged_accounts} flagged)
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDeleteCase(sc.case_id)}
                    className="ml-1.5 tn-text-faint hover:text-rose-500 cursor-pointer"
                    title="Delete saved case"
                  >
                    &times;
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragOver(false);
              setUploadedFiles(Array.from(e.dataTransfer.files || []));
            }}
            className={`lg:col-span-4 flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed p-6 text-center transition ${
              dragOver ? 'border-teal-500 bg-teal-500/10' : 'tn-subtle hover:border-teal-500/60'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              className="hidden"
              onChange={(e) => setUploadedFiles(Array.from(e.target.files || []))}
            />
            <UploadCloud className="mb-2 h-8 w-8 text-teal-500" />
            {uploadedFiles.length > 0 ? (
              <div className="text-xs">
                <div className="font-bold tn-text-main">{uploadedFiles.length} file(s) staged</div>
                <div className="mt-1 tn-text-muted">{uploadedFiles.map((f) => f.name).join(', ')}</div>
              </div>
            ) : (
              <div className="text-xs">
                <span className="font-semibold tn-text-main">Drop screenshots here</span> or{' '}
                <span className="font-semibold underline" style={{ color: 'var(--accent)' }}>
                  browse
                </span>
                <div className="mt-1 tn-text-faint">X/Twitter, Instagram, TikTok, Facebook, WhatsApp, Snapchat, YouTube, TrapNet</div>
              </div>
            )}
          </div>

          <div className="lg:col-span-8 flex flex-col justify-between gap-3">
            <div>
              <div className="mb-2 text-xs font-semibold tn-text-muted uppercase tracking-wider">
                Curated Samples (Multi-select)
              </div>
              <div className="flex flex-wrap gap-2">
                {samples.map((s) => {
                  const active = selectedSamples.has(s.path);
                  return (
                    <button
                      key={s.path}
                      type="button"
                      onClick={() => onToggleSample(s.path)}
                      className={`rounded-lg px-2.5 py-1.5 text-xs font-medium transition cursor-pointer ${
                        active
                          ? 'bg-teal-600 text-white shadow-sm'
                          : 'tn-pill tn-text-main hover:border-teal-500/50'
                      }`}
                    >
                      {s.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <button
                type="button"
                disabled={loading}
                onClick={() => runAnalysis()}
                className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
              >
                {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
                {loading ? 'Analyzing Stream...' : 'Analyze Selected / Uploaded'}
              </button>
              <button
                type="button"
                disabled={loading}
                onClick={() => {
                  onSelectAllInstagram();
                  const igPaths = samples.filter((s) => s.category === 'real_instagram').map((s) => s.path);
                  runAnalysis(igPaths);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 bg-teal-500/12 px-3.5 py-2 text-xs font-semibold hover:bg-teal-500/20 cursor-pointer"
                style={{ color: 'var(--accent)' }}
              >
                <Sparkles className="h-3.5 w-3.5" />
                Run Both Instagram Samples Together
              </button>
              <button
                type="button"
                onClick={() => {
                  onClear();
                  setUploadedFiles([]);
                  setResult(null);
                  setProgress(null);
                  setError(null);
                }}
                className="inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-medium tn-pill tn-text-muted hover:opacity-80 cursor-pointer"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear
              </button>
            </div>
          </div>
        </div>

        {loading && progress && (
          <div className="mt-4 rounded-xl p-3 tn-subtle">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="font-semibold tn-text-main">{progress.msg}</span>
              <span className="font-mono font-bold" style={{ color: 'var(--accent)' }}>
                {progress.pct}%
              </span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-teal-950/15">
              <div
                className="h-full rounded-full bg-gradient-to-r from-teal-500 to-indigo-500 transition-all duration-300"
                style={{ width: `${progress.pct}%` }}
              />
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2 text-xs text-rose-500">
            {error}
          </div>
        )}
      </div>

      {result && (
        <div className="space-y-5">
          {/* Save & Export Case Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl p-3.5 tn-card">
            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={caseTitle}
                onChange={(e) => setCaseTitle(e.target.value)}
                placeholder="Case title (e.g. IG Spam Burst #1)..."
                className="w-64 rounded-lg px-3 py-1.5 text-xs tn-subtle tn-text-main"
              />
              <button
                type="button"
                onClick={handleSaveCase}
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 cursor-pointer"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                Save Case
              </button>
              {saveNotice && <span className="text-xs font-medium text-emerald-600">{saveNotice}</span>}
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleExportCommentsCsv}
                className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold tn-pill tn-text-main hover:opacity-85 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Export Comments CSV
              </button>
              <button
                type="button"
                onClick={handleExportCaseJson}
                className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold tn-pill tn-text-main hover:opacity-85 cursor-pointer"
              >
                <Download className="h-3.5 w-3.5" />
                Export Case JSON
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {[
              ['Screenshots', result.screenshots.length, 'text-teal-600'],
              ['Accounts', result.summary.accounts_extracted, 'text-teal-600'],
              ['Comments', result.summary.comments_extracted, 'tn-text-main'],
              ['Suspicious', result.summary.suspicious_comments, 'text-rose-500'],
              ['Flagged Accounts', result.summary.flagged_accounts, 'text-amber-500'],
              ['Clusters', result.summary.clusters_found, 'text-indigo-500'],
            ].map(([lbl, val, cls]) => (
              <div key={String(lbl)} className="rounded-xl p-3.5 tn-card">
                <div className="text-[11px] font-semibold uppercase tn-text-muted">{lbl}</div>
                <div className={`mt-1 text-2xl font-extrabold ${cls}`}>{val}</div>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-xl p-5 tn-card">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-bold tn-text-main">Annotated Screenshot Evidence</h3>
                <span className="text-[11px] font-semibold text-rose-500">Red = suspicious comment</span>
              </div>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {result.screenshots.map((sc, idx) => (
                  <AnnotatedScreenshotCard
                    key={sc.filename + idx}
                    sc={sc}
                    comments={result.extracted_comments.filter((c) => c.screenshot_index === idx)}
                  />
                ))}
              </div>
            </div>

            <div className="rounded-xl p-5 tn-card">
              <div className="mb-3 flex items-center justify-between">
                <h3 className="text-sm font-bold tn-text-main">Reconstructed Network Graph (Cytoscape)</h3>
                <span className="text-[11px] tn-text-muted">Drag/scroll to inspect</span>
              </div>
              <div ref={cyRef} className="h-[400px] w-full rounded-xl tn-subtle" />
              <div className="mt-2.5 flex flex-wrap gap-4 text-[11px] tn-text-muted">
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-full bg-rose-500" /> Flagged Account
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-full bg-teal-600" /> Organic / Target
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-2.5 w-2.5 rounded-sm bg-indigo-500" /> Post Node
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <i className="h-0.5 w-3.5 bg-orange-500" /> Text / Co-burst Link
                </span>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-xl p-5 tn-card">
              <h3 className="mb-3 text-sm font-bold tn-text-main">Extracted Comments &amp; NLP Scores</h3>
              <div className="max-h-96 overflow-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 tn-card tn-text-muted">
                    <tr className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                      <th className="py-2 pr-2">Handle</th>
                      <th className="py-2 pr-2">Comment</th>
                      <th className="py-2 pr-2">Time</th>
                      <th className="py-2 pr-2">Score</th>
                      <th className="py-2">Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.extracted_comments.map((c, idx) => (
                      <tr key={idx} className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                        <td className="py-2 pr-2 font-mono font-semibold" style={{ color: 'var(--accent)' }}>{c.handle}</td>
                        <td className="py-2 pr-2 tn-text-main">{c.text}</td>
                        <td className="py-2 pr-2 tn-text-muted">{c.rel_time}</td>
                        <td className="py-2 pr-2 font-semibold">{pct(c.suspicious_score)}</td>
                        <td className="py-2">
                          {c.is_suspicious ? (
                            <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-500">
                              SUSPICIOUS
                            </span>
                          ) : (
                            <span className="rounded-full bg-emerald-500/15 px-2 py-0.5 text-[10px] font-bold text-emerald-600">
                              ORGANIC
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="rounded-xl p-5 tn-card">
              <h3 className="mb-3 text-sm font-bold tn-text-main">Verifiable Provenance Cards</h3>
              <div className="max-h-96 space-y-2.5 overflow-auto">
                {result.provenance_cards.length === 0 ? (
                  <p className="text-xs tn-text-muted">No accounts exceeded coordination threshold.</p>
                ) : (
                  result.provenance_cards.map((p) => (
                    <div
                      key={p.account_id}
                      className="rounded-lg border-l-4 border-l-rose-500 p-3 text-xs tn-subtle"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-bold tn-text-main">{p.handle}</span>
                        <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-500">
                          {p.role} &middot; {pct(p.coordination_score)}
                        </span>
                      </div>
                      <p className="mt-1.5 tn-text-muted">{p.summary}</p>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
