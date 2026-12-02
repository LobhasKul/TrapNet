import React, { useState } from 'react';
import { Loader2, Wand2 } from 'lucide-react';
import type { EvaluationReport, ProvenanceCard } from '../types';

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export const GeneratorTab: React.FC = () => {
  const [seed, setSeed] = useState(2026);
  const [scale, setScale] = useState(0.8);
  const [variants, setVariants] = useState(1);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<{
    seed: number;
    report: EvaluationReport;
    provenance_cards: ProvenanceCard[];
  } | null>(null);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('seed', String(seed));
      fd.append('scale', String(scale));
      fd.append('variants', String(variants));
      const res = await fetch('/api/generate-world', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Generation failed');
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-xl p-5 tn-card space-y-5">
      <div>
        <h2 className="text-base font-bold tn-text-main">
          Adversarial Synthetic World Generator &amp; Zero-Shot Verifier
        </h2>
        <p className="text-xs tn-text-muted">
          Synthesize an unseen social platform with planted bot clusters, impersonators, and bridges, then verify the trained TrapNet model zero-shot against the new ground truth.
        </p>
      </div>

      <form onSubmit={handleGenerate} className="flex flex-wrap items-end gap-4">
        <label className="flex flex-col gap-1 text-xs tn-text-muted">
          Random Seed
          <input
            type="number"
            min={1}
            max={99999}
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
            className="w-28 rounded-lg px-3 py-1.5 tn-subtle tn-text-main"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs tn-text-muted">
          Platform Scale
          <input
            type="number"
            min={0.5}
            max={1.5}
            step={0.1}
            value={scale}
            onChange={(e) => setScale(Number(e.target.value))}
            className="w-28 rounded-lg px-3 py-1.5 tn-subtle tn-text-main"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs tn-text-muted">
          Screenshot Variants
          <input
            type="number"
            min={1}
            max={2}
            value={variants}
            onChange={(e) => setVariants(Number(e.target.value))}
            className="w-28 rounded-lg px-3 py-1.5 tn-subtle tn-text-main"
          />
        </label>
        <button
          type="submit"
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
        >
          {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Wand2 className="h-3.5 w-3.5" />}
          {loading ? 'Generating & Verifying...' : 'Generate & Verify Zero-Shot'}
        </button>
      </form>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-500">
          {error}
        </div>
      )}

      {result && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <div className="rounded-xl p-3.5 tn-subtle">
              <div className="text-[11px] uppercase tn-text-muted">Zero-Shot Bot F1</div>
              <div className="mt-1 text-xl font-extrabold text-teal-600">
                {pct(result.report.cluster_detection.overall_bot_accounts.f1)}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-subtle">
              <div className="text-[11px] uppercase tn-text-muted">Coordinated Count</div>
              <div className="mt-1 text-xl font-extrabold tn-text-main">
                {result.report.coordinated_account_count.predicted} /{' '}
                {result.report.coordinated_account_count.true}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-subtle">
              <div className="text-[11px] uppercase tn-text-muted">Comment F1</div>
              <div className="mt-1 text-xl font-extrabold text-indigo-600">
                {pct(result.report.comment_classification.overall.f1)}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-subtle">
              <div className="text-[11px] uppercase tn-text-muted">Impersonators</div>
              <div className="mt-1 text-xl font-extrabold text-amber-600">
                {result.report.impersonation_detection.exact_pairs_found} /{' '}
                {result.report.impersonation_detection.true_pairs}
              </div>
            </div>
            <div className="rounded-xl p-3.5 tn-subtle">
              <div className="text-[11px] uppercase tn-text-muted">Bridge F1</div>
              <div className="mt-1 text-xl font-extrabold text-emerald-600">
                {pct(result.report.bridge_detection.f1)}
              </div>
            </div>
          </div>

          <div className="space-y-2">
            {result.provenance_cards.slice(0, 8).map((p) => (
              <div
                key={p.account_id}
                className="rounded-lg border-l-4 border-l-rose-500 p-3 text-xs tn-subtle"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold tn-text-main">@{p.handle}</span>
                  <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-500">
                    {p.role} &middot; {pct(p.coordination_score)}
                  </span>
                </div>
                <p className="mt-1 tn-text-muted">{p.summary}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
