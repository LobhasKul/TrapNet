import React, { useEffect, useMemo, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import { Maximize2, Search } from 'lucide-react';
import type { NetworkNode, NetworkResponse } from '../types';

interface Props {
  network: NetworkResponse | null;
  loading: boolean;
  isDark: boolean;
}

const CLUSTER_COLORS = ['#f43f5e', '#f97316', '#8b5cf6', '#ec4899', '#eab308'];
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function nodeColor(n: NetworkNode): string {
  if (n.predicted_role === 'impersonator') return '#eab308';
  if (n.predicted_role === 'bot_handler_bridge' || n.predicted_role === 'benign_bridge') return '#10b981';
  if (n.predicted_is_bot === 1) return CLUSTER_COLORS[Math.max(0, n.predicted_cluster_id) % CLUSTER_COLORS.length];
  return '#0d9488';
}

export const NetworkExplorerTab: React.FC<Props> = ({ network, loading, isDark }) => {
  const cyContainerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);
  const [roleFilter, setRoleFilter] = useState<string>('all');
  const [search, setSearch] = useState<string>('');
  const [searchFocused, setSearchFocused] = useState<boolean>(false);
  const [selected, setSelected] = useState<NetworkNode | null>(null);

  const searchMatches = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!network || !q) return [];
    return network.nodes
      .filter((n) => n.handle.toLowerCase().includes(q) || n.id.toLowerCase().includes(q))
      .slice(0, 6);
  }, [network, search]);

  const focusNode = (node: NetworkNode) => {
    setSelected(node);
    setSearchFocused(false);
    const cy = cyRef.current;
    if (!cy) return;
    const ele = cy.getElementById(node.id);
    if (ele.nonempty()) {
      cy.nodes().unselect();
      ele.select();
      cy.animate({ center: { eles: ele }, zoom: 1.8 }, { duration: 280 });
    }
  };

  useEffect(() => {
    if (!network || !cyContainerRef.current) return;
    const elements: cytoscape.ElementDefinition[] = [
      ...network.nodes.map((n) => ({
        data: {
          id: n.id,
          label: n.handle,
          color: nodeColor(n),
          size: n.predicted_role.includes('bridge') ? 17 : n.predicted_is_bot || n.predicted_role === 'impersonator' ? 13 : 9,
          role: n.predicted_role,
          raw: n,
        },
        position: { x: n.x * 520, y: n.y * 520 },
      })),
      ...network.edges.map((e, i) => ({
        data: { id: `ne_${i}`, source: e.source, target: e.target, coord: e.is_coordination },
      })),
    ];

    const cy = cytoscape({
      container: cyContainerRef.current,
      elements,
      layout: { name: 'preset' },
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)',
            width: 'data(size)',
            height: 'data(size)',
            'border-width': 1.3,
            'border-color': isDark ? '#080d0e' : '#ffffff',
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-width': 3,
            'border-color': isDark ? '#ffffff' : '#0c2326',
            label: 'data(label)',
            color: isDark ? '#ecfdf9' : '#0c2326',
            'font-size': 11,
            'font-weight': 700,
            'text-valign': 'top',
            'text-margin-y': -5,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 0.7,
            'line-color': isDark ? '#476366' : '#94a3b8',
            opacity: isDark ? 0.16 : 0.25,
            'curve-style': 'straight',
          },
        },
        {
          selector: 'edge[coord = 1]',
          style: { width: 1.2, 'line-color': '#f43f5e', opacity: 0.36 },
        },
      ],
    });

    cy.on('tap', 'node', (evt) => {
      const node = evt.target.data('raw') as NetworkNode;
      setSelected(node);
    });

    cyRef.current = cy;
    return () => {
      cy.destroy();
      cyRef.current = null;
    };
  }, [network, isDark]);

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const q = search.trim().toLowerCase();
    cy.nodes().forEach((ele) => {
      const raw = ele.data('raw') as NetworkNode;
      const matchRole = roleFilter === 'all' || raw.predicted_role === roleFilter;
      const matchSearch = !q || raw.handle.toLowerCase().includes(q) || raw.id.toLowerCase().includes(q);
      ele.style('opacity', matchRole && matchSearch ? 0.96 : 0.12);
    });
  }, [roleFilter, search]);

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      <div className="lg:col-span-8 rounded-xl p-5 tn-card">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold tn-text-main">
              Platform Network Graph (306 Accounts)
            </h2>
            <p className="text-xs tn-text-muted">
              Search a handle + press Enter (or click a node) to center &amp; inspect cross-modal forensics
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 tn-text-muted" />
              <input
                type="text"
                value={search}
                onFocus={() => setSearchFocused(true)}
                onBlur={() => setTimeout(() => setSearchFocused(false), 160)}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setSearchFocused(true);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && searchMatches.length > 0) {
                    e.preventDefault();
                    focusNode(searchMatches[0]);
                  }
                }}
                placeholder="Search @handle or ID..."
                className="rounded-lg py-1.5 pl-8 pr-3 text-xs tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
              />
              {searchFocused && searchMatches.length > 0 && (
                <div className="absolute left-0 top-9 z-30 w-60 rounded-xl p-1.5 tn-card shadow-xl">
                  {searchMatches.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onMouseDown={() => focusNode(m)}
                      className="flex w-full items-center justify-between rounded-lg px-2.5 py-1.5 text-left text-xs hover:bg-teal-500/12 cursor-pointer"
                    >
                      <span className="font-mono font-semibold tn-text-main">{m.handle}</span>
                      <span className="text-[10px] tn-text-muted">{m.predicted_role}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
            <select
              value={roleFilter}
              onChange={(e) => setRoleFilter(e.target.value)}
              className="rounded-lg px-2.5 py-1.5 text-xs tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
            >
              <option value="all">All Roles</option>
              <option value="coordinated_bot">Coordinated Bots</option>
              <option value="impersonator">Impersonators</option>
              <option value="bot_handler_bridge">Bot Handler Bridges</option>
              <option value="benign_bridge">Benign Bridges</option>
              <option value="organic">Organic Users</option>
            </select>
            <button
              type="button"
              onClick={() => cyRef.current?.fit(undefined, 25)}
              className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium tn-pill tn-text-main hover:opacity-80 cursor-pointer"
            >
              <Maximize2 className="h-3.5 w-3.5" />
              Fit
            </button>
          </div>
        </div>

        <div className="relative h-[540px] w-full rounded-xl tn-subtle">
          {loading && (
            <div className="absolute inset-0 z-10 grid place-items-center text-xs tn-text-muted">
              Loading platform network graph...
            </div>
          )}
          <div ref={cyContainerRef} className="h-full w-full" />
        </div>

        <div className="mt-3 flex flex-wrap gap-4 text-[11px] tn-text-muted">
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-rose-500" />Bot Cluster 0</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-orange-500" />Bot Cluster 1</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-violet-500" />Bot Cluster 2</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-pink-500" />Bot Cluster 3</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-yellow-500" />Impersonator</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-emerald-500" />Bridge</span>
          <span><i className="mr-1.5 inline-block h-2.5 w-2.5 rounded-full bg-teal-600" />Organic</span>
        </div>
      </div>

      <div className="lg:col-span-4 rounded-xl p-5 tn-card">
        <h2 className="mb-3 text-base font-bold tn-text-main">Account Forensics Inspector</h2>
        {!selected ? (
          <p className="text-xs tn-text-muted">
            Click any node or search by handle and press Enter to inspect its avatar, bio, GraphSAGE GNN score, NLP comment score, visual similarity, and provenance trail.
          </p>
        ) : (
          <div className="space-y-3.5 text-xs">
            <div className="flex items-center gap-3">
              {selected.avatar_url && (
                <img
                  src={selected.avatar_url}
                  alt={selected.handle}
                  className="h-14 w-14 rounded-full border-2 border-teal-500 object-cover"
                />
              )}
              <div>
                <div className="text-sm font-bold tn-text-main">{selected.display_name}</div>
                <div className="font-mono tn-text-muted">
                  {selected.handle} ({selected.id})
                </div>
                <span
                  className={`mt-1 inline-block rounded-full px-2 py-0.5 text-[10px] font-bold ${
                    selected.predicted_is_bot
                      ? 'bg-rose-500/15 text-rose-500'
                      : selected.predicted_role === 'impersonator'
                      ? 'bg-amber-500/15 text-amber-600'
                      : 'bg-emerald-500/15 text-emerald-600'
                  }`}
                >
                  {selected.predicted_role}
                </span>
              </div>
            </div>

            <p className="tn-text-muted">{selected.bio || 'No bio listed'}</p>

            <div className="space-y-1.5">
              {[
                ['Followers / Following', `${selected.followers} / ${selected.following}`],
                ['Coordination Score', pct(selected.coordination_score)],
                ['GraphSAGE GNN Score', pct(selected.gnn_score)],
                ['NLP Comment Score', pct(selected.nlp_score)],
                ['Max Avatar Similarity', pct(selected.avatar_max_sim)],
                ['Pred / True Cluster', `${selected.predicted_cluster_id} / ${selected.true_cluster_id}`],
              ].map(([k, v]) => (
                <div key={k} className="flex items-center justify-between rounded-lg px-3 py-2 tn-subtle">
                  <span className="tn-text-muted">{k}</span>
                  <span className="font-mono font-bold" style={{ color: 'var(--accent)' }}>{v}</span>
                </div>
              ))}
            </div>

            <div className="rounded-lg border-l-4 border-l-teal-500 p-3 tn-subtle">
              <div className="font-bold tn-text-main">Provenance Trail</div>
              <div className="mt-1 tn-text-muted">{selected.provenance}</div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
