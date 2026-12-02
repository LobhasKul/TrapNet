import React, { useEffect, useState } from 'react';
import { ArrowRight } from 'lucide-react';
import type { CommentRecord, OverviewResponse } from '../types';

interface Props {
  data: OverviewResponse;
  isDark: boolean;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export const ForensicsTab: React.FC<Props> = ({ data }) => {
  const [difficulty, setDifficulty] = useState<string>('all');
  const [suspOnly, setSuspOnly] = useState<boolean>(false);
  const [comments, setComments] = useState<CommentRecord[]>([]);

  useEffect(() => {
    const params = new URLSearchParams({ limit: '80', suspicious_only: String(suspOnly) });
    if (difficulty !== 'all') params.set('difficulty', difficulty);
    fetch(`/api/comments?${params.toString()}`)
      .then((r) => r.json())
      .then((d) => setComments(d.comments || []))
      .catch(() => {});
  }, [difficulty, suspOnly]);

  return (
    <div className="space-y-5">
      {/* Impersonators */}
      <div className="rounded-xl p-5 tn-card">
        <div className="mb-4">
          <h2 className="text-base font-bold tn-text-main">
            Visual + Handle Impersonation Detection
          </h2>
          <p className="text-xs tn-text-muted">
            Cross-modal linking of cropped/brightened avatars (Avatar CNN) and homoglyph/typosquatted handles
          </p>
        </div>
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
          {data.impersonators.map((im) => (
            <div key={im.impersonator} className="rounded-xl p-4 text-xs tn-subtle">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  {im.impersonator_avatar && (
                    <img
                      src={im.impersonator_avatar}
                      alt={im.impersonator_handle}
                      className="h-11 w-11 shrink-0 rounded-full border-2 border-amber-500 object-cover"
                    />
                  )}
                  <div className="min-w-0">
                    <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-[10px] font-bold text-amber-600">
                      Impersonator
                    </span>
                    <div className="mt-0.5 truncate font-mono font-bold tn-text-main">
                      @{im.impersonator_handle}
                    </div>
                    <div className="whitespace-nowrap tn-text-faint">{im.impersonator_followers} followers</div>
                  </div>
                </div>
                <ArrowRight className="h-4 w-4 shrink-0 tn-text-faint" />
                <div className="flex items-center gap-2.5 min-w-0">
                  {im.target_avatar && (
                    <img
                      src={im.target_avatar}
                      alt={im.target_handle}
                      className="h-11 w-11 shrink-0 rounded-full border-2 border-teal-500 object-cover"
                    />
                  )}
                  <div className="min-w-0">
                    <span className="rounded-full bg-teal-500/15 px-2 py-0.5 text-[10px] font-bold text-teal-600">
                      Target
                    </span>
                    <div className="mt-0.5 truncate font-mono font-bold tn-text-main">
                      @{im.target_handle}
                    </div>
                    <div className="whitespace-nowrap tn-text-faint">{im.target_followers} followers</div>
                  </div>
                </div>
              </div>
              <div className="mt-3 border-t pt-2 text-[11px] tn-text-muted" style={{ borderColor: 'var(--border-card)' }}>
                Confidence <strong className="tn-text-main">{pct(im.confidence)}</strong> &middot;
                Handle Sim {pct(im.handle_similarity)} &middot; Avatar Sim {pct(im.avatar_similarity)}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Bridges */}
      <div className="rounded-xl p-5 tn-card">
        <div className="mb-4">
          <h2 className="text-base font-bold tn-text-main">Bridge Account Intelligence</h2>
          <p className="text-xs tn-text-muted">
            Identified via Louvain Participation Coefficient &amp; cross-community reciprocal links
          </p>
        </div>
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2">
          {data.bridges.map((b) => (
            <div key={b.account_id} className="rounded-xl p-4 text-xs tn-subtle">
              <div className="mb-2.5 flex items-center justify-between">
                <span className="font-mono text-sm font-bold tn-text-main">
                  @{b.handle} ({b.account_id})
                </span>
                <span
                  className={`rounded-full px-2.5 py-0.5 text-[10px] font-bold ${
                    b.bridge_type === 'bot_handler'
                      ? 'bg-rose-500/15 text-rose-500'
                      : 'bg-emerald-500/15 text-emerald-600'
                  }`}
                >
                  {b.bridge_type}
                </span>
              </div>
              <div className="space-y-1.5">
                <div className="flex justify-between rounded px-2.5 py-1.5 tn-pill">
                  <span className="tn-text-muted">Participation Coefficient</span>
                  <strong className="font-mono" style={{ color: 'var(--accent)' }}>{b.participation_coeff}</strong>
                </div>
                <div className="flex justify-between rounded px-2.5 py-1.5 tn-pill">
                  <span className="tn-text-muted">2nd-Community Reciprocal Links</span>
                  <strong className="font-mono" style={{ color: 'var(--accent)' }}>
                    {b.second_community_reciprocal_links}
                  </strong>
                </div>
                <div className="flex justify-between rounded px-2.5 py-1.5 tn-pill">
                  <span className="tn-text-muted">Coordination Score</span>
                  <strong className="font-mono" style={{ color: 'var(--accent)' }}>{pct(b.coordination_score)}</strong>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Comment Forensics Table */}
      <div className="rounded-xl p-5 tn-card">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold tn-text-main">Comment Forensics Explorer</h2>
            <p className="text-xs tn-text-muted">
              Sentence-BERT + stylometry + cross-comment similarity across Difficulty Levels 1–4
            </p>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={difficulty}
              onChange={(e) => setDifficulty(e.target.value)}
              className="rounded-lg px-2.5 py-1.5 text-xs tn-subtle tn-text-main"
            >
              <option value="all">All Difficulty Levels</option>
              <option value="1">Level 1 (Copy-Paste)</option>
              <option value="2">Level 2 (Paraphrased)</option>
              <option value="3">Level 3 (Staggered Prefix)</option>
              <option value="4">Level 4 (Subtle Promo)</option>
              <option value="0">Organic Comments</option>
            </select>
            <label className="flex items-center gap-1.5 text-xs tn-text-main">
              <input
                type="checkbox"
                checked={suspOnly}
                onChange={(e) => setSuspOnly(e.target.checked)}
                className="accent-teal-600"
              />
              Flagged Only
            </label>
          </div>
        </div>
        <div className="max-h-96 overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 tn-card tn-text-muted">
              <tr className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                <th className="py-2 pr-3">ID</th>
                <th className="py-2 pr-3">Post</th>
                <th className="py-2 pr-3">Handle</th>
                <th className="py-2 pr-3">Comment</th>
                <th className="py-2 pr-3">Diff</th>
                <th className="py-2 pr-3">Score</th>
                <th className="py-2 pr-3">Sim</th>
                <th className="py-2">Truth</th>
              </tr>
            </thead>
            <tbody>
              {comments.map((c) => (
                <tr key={c.comment_id} className="border-b" style={{ borderColor: 'var(--border-card)' }}>
                  <td className="py-2 pr-3 font-mono tn-text-faint">{c.comment_id}</td>
                  <td className="py-2 pr-3 font-mono tn-text-faint">{c.post_id}</td>
                  <td className="py-2 pr-3 font-mono font-semibold" style={{ color: 'var(--accent)' }}>@{c.handle}</td>
                  <td className="py-2 pr-3 tn-text-main">{c.text}</td>
                  <td className="py-2 pr-3">{c.difficulty_level ? `L${c.difficulty_level}` : 'Organic'}</td>
                  <td className="py-2 pr-3 font-semibold">{pct(c.suspicious_score)}</td>
                  <td className="py-2 pr-3 tn-text-muted">{pct(c.max_similarity)}</td>
                  <td className="py-2">
                    {c.true_suspicious ? (
                      <span className="rounded-full bg-rose-500/15 px-2 py-0.5 text-[10px] font-bold text-rose-500">
                        Bot
                      </span>
                    ) : (
                      <span className="rounded-full px-2 py-0.5 text-[10px] font-bold tn-pill tn-text-muted">
                        Human
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
