import React, { useEffect, useMemo, useRef, useState } from 'react';
import cytoscape from 'cytoscape';
import {
  Eye, EyeOff, Globe, Info, Lock, Maximize2, Search,
  User, Users, X, ZoomIn, ZoomOut,
} from 'lucide-react';
import type { NetworkNode, NetworkResponse } from '../types';

interface Props {
  network: NetworkResponse | null;
  loading: boolean;
  isDark: boolean;
}

type FocusGroup = 'all' | 'impersonator' | 'bridge' | 'organic' | `ring_${number}`;

const CLUSTER_COLORS = ['#f43f5e', '#f97316', '#8b5cf6', '#ec4899', '#eab308'];
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function nodeColor(n: NetworkNode): string {
  if (n.predicted_role === 'impersonator')       return '#eab308';
  if (n.predicted_role === 'bot_handler_bridge') return '#ef4444';
  if (n.predicted_role === 'benign_bridge')      return '#10b981';
  if (n.predicted_is_bot === 1)
    return CLUSTER_COLORS[Math.max(0, n.predicted_cluster_id) % CLUSTER_COLORS.length];
  return '#0d9488';
}

function nodeShape(n: NetworkNode): string {
  if (n.predicted_role === 'impersonator') return 'star';
  if (n.predicted_role.includes('bridge')) return 'diamond';
  if (n.predicted_is_bot === 1) return 'round-rectangle';
  return 'ellipse';
}

function roleLabel(role: string): string {
  const map: Record<string, string> = {
    coordinated_bot:    'Coordinated Bot',
    impersonator:       'Impersonator',
    bot_handler_bridge: 'Bot Handler Bridge',
    benign_bridge:      'Benign Bridge',
    organic:            'Organic Account',
  };
  return map[role] ?? role;
}

function roleBadgeClass(role: string): string {
  if (role === 'coordinated_bot' || role === 'bot_handler_bridge')
    return 'bg-rose-50 text-rose-600 border-rose-200';
  if (role === 'impersonator')
    return 'bg-amber-50 text-amber-700 border-amber-200';
  if (role.includes('bridge'))
    return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  return 'bg-slate-50 text-slate-600 border-slate-200';
}

function LegendItem({ color, label, shape = 'rounded-full' }: { color: string; label: string; shape?: string }) {
  return (
    <span className="flex items-center gap-1.5 text-[11px] tn-text-muted">
      <span className={`inline-block h-3 w-3 shrink-0 ${shape}`} style={{ backgroundColor: color }} />
      {label}
    </span>
  );
}

function ScoreBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div>
      <div className="flex items-center justify-between text-[11px] mb-1">
        <span className="tn-text-faint">{label}</span>
        <span className="font-bold tabular-nums" style={{ color }}>{pct(value)}</span>
      </div>
      <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-200/70">
        <div className="h-full rounded-full" style={{ width: `${Math.min(100, value * 100)}%`, backgroundColor: color }} />
      </div>
    </div>
  );
}

/**
 * Compute organized, non-overlapping positions with compound parent containers:
 * Bot Rings (left 2x2) -> Bridges & Impersonators (center spine) -> Organic Community (right grid).
 */
function buildCytoscapeElements(
  network: NetworkResponse,
  layoutMode: 'clustered' | 'spring',
): { elements: cytoscape.ElementDefinition[]; ringIds: number[] } {
  const byCluster = new Map<number, NetworkNode[]>();
  const bridges: NetworkNode[] = [];
  const impersonators: NetworkNode[] = [];
  const organics: NetworkNode[] = [];

  for (const n of network.nodes) {
    if (n.predicted_role === 'impersonator') {
      impersonators.push(n);
    } else if (n.predicted_role.includes('bridge')) {
      bridges.push(n);
    } else if (n.predicted_is_bot === 1 && n.predicted_cluster_id >= 0) {
      const list = byCluster.get(n.predicted_cluster_id) ?? [];
      list.push(n);
      byCluster.set(n.predicted_cluster_id, list);
    } else {
      organics.push(n);
    }
  }

  const ringIds = Array.from(byCluster.keys()).sort((a, b) => a - b);
  const nodeById = new Map(network.nodes.map(n => [n.id, n]));
  const elements: cytoscape.ElementDefinition[] = [];

  if (layoutMode === 'clustered') {
    const pushSpacers = (parentId: string, cx: number, cy: number, halfW: number, halfH: number) => {
      elements.push(
        { data: { id: `${parentId}_tl`, parent: parentId, isSpacer: 1 }, position: { x: cx - halfW, y: cy - halfH } },
        { data: { id: `${parentId}_br`, parent: parentId, isSpacer: 1 }, position: { x: cx + halfW, y: cy + halfH } },
      );
    };

    ringIds.forEach((cid, idx) => {
      const members = byCluster.get(cid) ?? [];
      const col = idx % 2;
      const row = Math.floor(idx / 2);
      const cx = -380 + col * 380;
      const cy = -205 + row * 400;
      const ringColor = CLUSTER_COLORS[cid % CLUSTER_COLORS.length];

      elements.push({
        data: {
          id: `grp_ring_${cid}`,
          label: `Bot Ring #${cid + 1} (${members.length} bots)`,
          groupColor: ringColor,
          isGroup: 1,
        },
      });
      pushSpacers(`grp_ring_${cid}`, cx, cy, 132, 132);

      const radius = 128;
      members.forEach((n, mi) => {
        const angle = (2 * Math.PI * mi) / Math.max(1, members.length) - Math.PI / 2;
        elements.push({
          data: {
            id: n.id,
            parent: `grp_ring_${cid}`,
            label: n.handle,
            color: nodeColor(n),
            shape: nodeShape(n),
            size: 18,
            role: n.predicted_role,
            clusterId: cid,
            keyNode: 0,
            raw: n,
          },
          position: { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius },
        });
      });
    });

    const SPINE_X = 295;
    if (bridges.length > 0) {
      elements.push({
        data: {
          id: 'grp_bridges',
          label: `Bridge Accounts (${bridges.length})`,
          groupColor: '#10b981',
          isGroup: 1,
        },
      });
      pushSpacers('grp_bridges', SPINE_X, -205, 96, 132);
      bridges.forEach((n, bi) => {
        const yOff = (bi - (bridges.length - 1) / 2) * 86;
        elements.push({
          data: {
            id: n.id,
            parent: 'grp_bridges',
            label: n.handle,
            color: nodeColor(n),
            shape: 'diamond',
            size: 24,
            role: n.predicted_role,
            clusterId: n.predicted_cluster_id,
            keyNode: 1,
            raw: n,
          },
          position: { x: SPINE_X, y: -205 + yOff },
        });
      });
    }

    if (impersonators.length > 0) {
      elements.push({
        data: {
          id: 'grp_impersonators',
          label: `Impersonators (${impersonators.length})`,
          groupColor: '#eab308',
          isGroup: 1,
        },
      });
      pushSpacers('grp_impersonators', SPINE_X, 195, 96, 132);
      const impCols = 2;
      const impRows = Math.ceil(impersonators.length / impCols);
      impersonators.forEach((n, ii) => {
        const col = ii % impCols;
        const row = Math.floor(ii / impCols);
        elements.push({
          data: {
            id: n.id,
            parent: 'grp_impersonators',
            label: n.handle,
            color: nodeColor(n),
            shape: 'star',
            size: 24,
            role: n.predicted_role,
            clusterId: n.predicted_cluster_id,
            keyNode: 1,
            raw: n,
          },
          position: {
            x: SPINE_X + (col - 0.5) * 112,
            y: 195 + (row - (impRows - 1) / 2) * 84,
          },
        });
      });
    }

    if (organics.length > 0) {
      elements.push({
        data: {
          id: 'grp_organic',
          label: `Organic Community (${organics.length} accounts)`,
          groupColor: '#0d9488',
          isGroup: 1,
        },
      });
      const cols = 12;
      organics.forEach((n, oi) => {
        const col = oi % cols;
        const row = Math.floor(oi / cols);
        elements.push({
          data: {
            id: n.id,
            parent: 'grp_organic',
            label: n.handle,
            color: nodeColor(n),
            shape: 'ellipse',
            size: 13,
            role: n.predicted_role,
            clusterId: -1,
            keyNode: 0,
            raw: n,
          },
          position: { x: 525 + col * 42, y: -335 + row * 35 },
        });
      });
    }
  } else {
    network.nodes.forEach(n => {
      elements.push({
        data: {
          id: n.id,
          label: n.handle,
          color: nodeColor(n),
          shape: nodeShape(n),
          size: n.predicted_role.includes('bridge') ? 22 : n.predicted_is_bot || n.predicted_role === 'impersonator' ? 16 : 11,
          role: n.predicted_role,
          clusterId: n.predicted_cluster_id,
          keyNode: n.predicted_role.includes('bridge') || n.predicted_role === 'impersonator' ? 1 : 0,
          raw: n,
        },
        position: { x: n.x * 580, y: n.y * 580 },
      });
    });
  }

  network.edges.forEach((e, i) => {
    const src = nodeById.get(e.source);
    const tgt = nodeById.get(e.target);
    const sameCluster = Boolean(
      src && tgt &&
      src.predicted_is_bot === 1 && tgt.predicted_is_bot === 1 &&
      src.predicted_cluster_id === tgt.predicted_cluster_id
    );
    const touchesBridge = Boolean(
      (src && src.predicted_role.includes('bridge')) ||
      (tgt && tgt.predicted_role.includes('bridge'))
    );
    elements.push({
      data: {
        id: `ne_${i}`,
        source: e.source,
        target: e.target,
        coord: e.is_coordination,
        signalEdge: (e.is_coordination === 1 && sameCluster) || touchesBridge ? 1 : 0,
      },
    });
  });

  return { elements, ringIds };
}

export const NetworkExplorerTab: React.FC<Props> = ({ network, loading, isDark }) => {
  const cyContainerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<cytoscape.Core | null>(null);

  const [layoutMode, setLayoutMode]       = useState<'clustered' | 'spring'>('clustered');
  const [focusGroup, setFocusGroup]       = useState<FocusGroup>('all');
  const [showAllEdges, setShowAllEdges]   = useState<boolean>(false);
  const [search, setSearch]               = useState<string>('');
  const [searchFocused, setSearchFocused] = useState<boolean>(false);
  const [selected, setSelected]           = useState<NetworkNode | null>(null);
  const [showLimits, setShowLimits]       = useState<boolean>(false);

  const ringIds = useMemo(() => {
    if (!network) return [];
    const s = new Set<number>();
    network.nodes.forEach(n => {
      if (n.predicted_is_bot === 1 && n.predicted_cluster_id >= 0 && !n.predicted_role.includes('bridge') && n.predicted_role !== 'impersonator') {
        s.add(n.predicted_cluster_id);
      }
    });
    return Array.from(s).sort((a, b) => a - b);
  }, [network]);

  const searchMatches = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!network || !q) return [];
    return network.nodes
      .filter(n => n.handle.toLowerCase().includes(q) || n.id.toLowerCase().includes(q))
      .slice(0, 8);
  }, [network, search]);

  const selectAndZoom = (node: NetworkNode) => {
    setSelected(node);
    setSearchFocused(false);
    setSearch('');
    const cy = cyRef.current;
    if (!cy) return;
    const ele = cy.getElementById(node.id);
    if (ele.nonempty()) {
      cy.nodes().unselect();
      ele.select();
      cy.animate({ center: { eles: ele }, zoom: 1.85 }, { duration: 280 });
    }
  };

  // Build Cytoscape instance
  useEffect(() => {
    if (!network || !cyContainerRef.current) return;
    const { elements } = buildCytoscapeElements(network, layoutMode);
    const labelColor = isDark ? '#e2e8f0' : '#0f172a';
    const labelBg = isDark ? '#0f172a' : '#ffffff';

    const cy = cytoscape({
      container: cyContainerRef.current,
      elements,
      layout: { name: 'preset', fit: true, padding: 42 },
      wheelSensitivity: 0.25,
      style: [
        {
          selector: 'node[isGroup = 1]',
          style: {
            shape: 'round-rectangle',
            'background-color': 'data(groupColor)',
            'background-opacity': isDark ? 0.12 : 0.06,
            'border-width': 1.5,
            'border-color': 'data(groupColor)',
            'border-opacity': 0.45,
            padding: '26px',
            label: 'data(label)',
            'text-valign': 'top',
            'text-halign': 'center',
            'text-margin-y': -10,
            'font-size': 13,
            'font-weight': 700,
            color: labelColor,
            'text-background-color': labelBg,
            'text-background-opacity': 0.92,
            'text-background-padding': '4px',
            'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'node[isSpacer = 1]',
          style: {
            width: 1,
            height: 1,
            opacity: 0,
            'border-width': 0,
            events: 'no',
          },
        },
        {
          selector: 'node[isGroup != 1][isSpacer != 1]',
          style: {
            'background-color': 'data(color)',
            shape: 'data(shape)' as never,
            width: 'data(size)',
            height: 'data(size)',
            'border-width': 1.8,
            'border-color': isDark ? '#0f172a' : '#ffffff',
            'border-opacity': 0.95,
            color: labelColor,
            'text-valign': 'top',
            'text-margin-y': -5,
            'text-background-color': labelBg,
            'text-background-padding': '2px',
            'text-background-shape': 'roundrectangle',
          },
        },
        {
          selector: 'node[keyNode = 1]',
          style: {
            label: 'data(label)',
            color: labelColor,
            'font-size': 10,
            'font-weight': 700,
            'text-valign': 'top',
            'text-margin-y': -5,
            'text-background-color': labelBg,
            'text-background-opacity': 0.85,
            'text-background-padding': '2px',
          },
        },
        {
          selector: 'node:selected',
          style: {
            'border-width': 3.5,
            'border-color': '#0d9488',
            label: 'data(label)',
            color: labelColor,
            'font-size': 12,
            'font-weight': 800,
            'text-valign': 'top',
            'text-margin-y': -7,
            'text-background-color': labelBg,
            'text-background-opacity': 0.95,
            'text-background-padding': '3px',
            'z-index': 999,
          },
        },
        {
          selector: 'edge',
          style: {
            width: 0.9,
            'line-color': isDark ? '#64748b' : '#94a3b8',
            opacity: 0.25,
            'curve-style': 'bezier',
          },
        },
        {
          selector: 'edge[coord = 1]',
          style: {
            width: 1.8,
            'line-color': '#f43f5e',
            opacity: 0.72,
            'line-style': 'dashed',
            'line-dash-pattern': [5, 3],
          },
        },
      ],
    });

    cy.on('tap', 'node[isGroup != 1][isSpacer != 1]', evt => {
      const node = evt.target.data('raw') as NetworkNode;
      setSelected(node);
    });
    cy.on('tap', evt => {
      if (evt.target === cy) setSelected(null);
    });

    cyRef.current = cy;
    return () => { cy.destroy(); cyRef.current = null; };
  }, [network, layoutMode, isDark]);

  // Apply filter, search, edge clutter toggle, and selected 1-hop neighborhood highlight
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const q = search.trim().toLowerCase();
    const showGroupLabels = focusGroup !== 'all';

    const selectedEle = selected ? cy.getElementById(selected.id) : cy.collection();
    const neighborhood = selectedEle.nonempty() ? selectedEle.closedNeighborhood() : cy.collection();

    cy.nodes('[isGroup != 1][isSpacer != 1]').forEach(ele => {
      const raw = ele.data('raw') as NetworkNode;
      let matchGroup = true;
      if (focusGroup === 'impersonator') matchGroup = raw.predicted_role === 'impersonator';
      else if (focusGroup === 'bridge') matchGroup = raw.predicted_role.includes('bridge');
      else if (focusGroup === 'organic') matchGroup = raw.predicted_is_bot === 0 && raw.predicted_role === 'organic';
      else if (focusGroup.startsWith('ring_')) {
        const cid = Number(focusGroup.slice(5));
        matchGroup = raw.predicted_is_bot === 1 && raw.predicted_cluster_id === cid;
      }

      const matchSearch = !q || raw.handle.toLowerCase().includes(q) || raw.id.includes(q);
      const inSelectedHood = !selected || neighborhood.contains(ele);
      const active = matchGroup && matchSearch && inSelectedHood;

      ele.style('opacity', active ? 1 : 0.10);
      const revealLabel =
        (selected && neighborhood.contains(ele)) ||
        (showGroupLabels && matchGroup) ||
        ele.data('keyNode') === 1 ||
        Boolean(q && matchSearch);
      ele.style('label', revealLabel ? ele.data('label') : '');
      ele.style('font-size', revealLabel ? 10 : 0);
      ele.style('text-background-opacity', revealLabel ? 0.85 : 0);
    });

    cy.edges().forEach(ele => {
      const isCoord = ele.data('coord') === 1;
      const isSignal = ele.data('signalEdge') === 1;
      if (selected) {
        const connectedToSelected = neighborhood.contains(ele.source()) && neighborhood.contains(ele.target()) &&
          (ele.source().id() === selected.id || ele.target().id() === selected.id);
        ele.style('opacity', connectedToSelected ? (isCoord ? 0.95 : 0.72) : 0.04);
        ele.style('width', connectedToSelected ? (isCoord ? 2.6 : 1.8) : 0.8);
      } else {
        const srcOp = parseFloat(ele.source().style('opacity') as string);
        const tgtOp = parseFloat(ele.target().style('opacity') as string);
        const bothVisible = srcOp > 0.5 && tgtOp > 0.5;
        if (!bothVisible) {
          ele.style('opacity', 0.02);
        } else if (!showAllEdges && !isSignal) {
          ele.style('opacity', 0);
        } else {
          ele.style('opacity', isCoord ? 0.72 : showAllEdges ? 0.25 : 0.18);
        }
        ele.style('width', isCoord ? 1.8 : 0.9);
      }
    });
  }, [focusGroup, search, showAllEdges, selected]);

  const handleGroupPill = (fg: FocusGroup) => {
    setFocusGroup(fg);
    setSelected(null);
    const cy = cyRef.current;
    if (!cy) return;
    if (fg === 'all') {
      cy.animate({ fit: { eles: cy.elements(), padding: 28 } }, { duration: 280 });
      return;
    }
    const targetEles = cy.nodes('[isGroup != 1][isSpacer != 1]').filter(ele => {
      const raw = ele.data('raw') as NetworkNode;
      if (fg === 'impersonator') return raw.predicted_role === 'impersonator';
      if (fg === 'bridge') return raw.predicted_role.includes('bridge');
      if (fg === 'organic') return raw.predicted_is_bot === 0 && raw.predicted_role === 'organic';
      if (fg.startsWith('ring_')) return raw.predicted_is_bot === 1 && raw.predicted_cluster_id === Number(fg.slice(5));
      return true;
    });
    if (targetEles.nonempty()) {
      cy.animate({ fit: { eles: targetEles, padding: 48 } }, { duration: 300 });
    }
  };

  const stats = useMemo(() => {
    if (!network) return null;
    const bots       = network.nodes.filter(n => n.predicted_is_bot === 1).length;
    const impers     = network.nodes.filter(n => n.predicted_role === 'impersonator').length;
    const bridge     = network.nodes.filter(n => n.predicted_role.includes('bridge')).length;
    const organic    = network.nodes.filter(n => n.predicted_is_bot === 0 && n.predicted_role === 'organic').length;
    const coordEdges = network.edges.filter(e => e.is_coordination === 1).length;
    return { total: network.nodes.length, bots, impers, bridge, organic, coordEdges };
  }, [network]);

  return (
    <div className="space-y-5">

      {/* Header + Stats */}
      <div className="rounded-2xl tn-card overflow-hidden">
        <div className="px-6 py-4 border-b border-[var(--border-card)] flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold tn-text-main">Account Network Map</h2>
            <p className="text-xs tn-text-muted mt-0.5">
              Bot rings are grouped cleanly on the left, bridge &amp; impersonator accounts in the center spine, and organic users on the right.
              Click any node to isolate its direct connections.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowLimits(p => !p)}
            className="inline-flex items-center gap-1.5 rounded-xl tn-pill px-3.5 py-2 text-xs font-semibold text-teal-700 cursor-pointer hover:border-teal-400"
          >
            <Info className="h-3.5 w-3.5" />
            Private accounts, IP, MAC &amp; location guide
          </button>
        </div>

        {stats && (
          <div className="grid grid-cols-2 divide-x divide-y sm:grid-cols-3 lg:grid-cols-6 divide-[var(--border-card)]">
            {[
              { label: 'Total accounts',    val: stats.total,      color: '#0d9488' },
              { label: 'Bot accounts',      val: stats.bots,       color: '#f43f5e' },
              { label: 'Impersonators',     val: stats.impers,     color: '#eab308' },
              { label: 'Bridge accounts',   val: stats.bridge,     color: '#10b981' },
              { label: 'Organic',           val: stats.organic,    color: '#6366f1' },
              { label: 'Coordinated links', val: stats.coordEdges, color: '#f97316' },
            ].map(({ label, val, color }) => (
              <div key={label} className="px-5 py-4 text-center">
                <div className="text-2xl font-black tabular-nums" style={{ color }}>{val}</div>
                <div className="text-[11px] tn-text-faint mt-0.5">{label}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Private Accounts + IP / MAC / Location Forensics Guide */}
      {showLimits && (
        <div className="rounded-2xl tn-card p-5 space-y-4">
          <div className="flex items-start justify-between gap-2">
            <h3 className="text-sm font-bold tn-text-main">How Private Accounts, IP, MAC &amp; Location Forensics Work</h3>
            <button type="button" onClick={() => setShowLimits(false)} className="tn-text-faint hover:tn-text-main cursor-pointer">
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            <div className="rounded-xl border border-amber-200 bg-amber-50/90 p-4 space-y-2">
              <div className="flex items-center gap-2 text-sm font-bold text-amber-800">
                <Lock className="h-4 w-4 text-amber-600" /> How to catch a PRIVATE fake account
              </div>
              {[
                '1. Locked Profile Card: Screenshot their visible private profile header (avatar, handle, bio, followers vs following) and upload it in Investigate -> Check a Profile.',
                '2. Handle & Avatar Check: Even when posts are hidden, TrapNet flags homoglyph spoofs (e.g. @v1rat.k0hli), follow-farm ratios (following 1,800 / 12 followers), and reused CNN avatars.',
                '3. Public Comment Trail: Upload screenshots of public posts where the private account left comments or group chats — TrapNet links them into bot clusters.',
                '4. External Scams / Emails: Check any phishing email or WhatsApp/Telegram lure shared in their bio using Investigate -> Check an Email.',
              ].map((tip, i) => (
                <div key={i} className="text-xs text-amber-900 leading-relaxed">{tip}</div>
              ))}
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-2">
              <div className="flex items-center gap-2 text-sm font-bold text-slate-800">
                <Globe className="h-4 w-4 text-teal-600" /> Can TrapNet track IP Address, MAC Address, or Location?
              </div>
              <div className="text-xs text-rose-800">
                <strong>MAC Address — Never:</strong> Hardware MAC addresses stay on local Wi-Fi/LAN hops and never exist inside screenshots, URLs, or emails.
              </div>
              <div className="text-xs text-rose-800">
                <strong>Poster&apos;s Home IP — Not in Screenshots:</strong> Social platforms serve images via CDNs and strip uploader IPs. TrapNet never uses covert tracking links.
              </div>
              <div className="text-xs text-emerald-800">
                <strong>What TrapNet DOES extract legitimately:</strong> (1) <strong>EXIF Camera / Software / GPS</strong> when intact on raw uploads, (2) <strong>OCR phone codes (+91/+1), currencies &amp; timestamps</strong> for region/timezone clues, and (3) <strong>SMTP Received Relay IPs, SPF/DKIM/DMARC &amp; DNS Host IPs</strong> in Check an Email!
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Graph + Inspector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">

        <div className="lg:col-span-8 rounded-2xl tn-card p-5 space-y-3">

          {/* Quick Ring / Role Filter Pills */}
          <div className="flex flex-wrap items-center gap-1.5">
            {[
              { id: 'all' as FocusGroup, label: `All (${network?.nodes.length ?? 0})` },
              ...ringIds.map(cid => ({ id: `ring_${cid}` as FocusGroup, label: `Bot Ring #${cid + 1}` })),
              { id: 'bridge' as FocusGroup, label: `Bridges (${stats?.bridge ?? 0})` },
              { id: 'impersonator' as FocusGroup, label: `Impersonators (${stats?.impers ?? 0})` },
              { id: 'organic' as FocusGroup, label: `Organic (${stats?.organic ?? 0})` },
            ].map(pill => (
              <button
                key={pill.id}
                type="button"
                onClick={() => handleGroupPill(pill.id)}
                className={`rounded-full px-3 py-1 text-[11px] font-semibold transition cursor-pointer ${
                  focusGroup === pill.id
                    ? 'bg-teal-600 text-white shadow-sm'
                    : 'tn-pill tn-text-muted hover:border-teal-400'
                }`}
              >
                {pill.label}
              </button>
            ))}
          </div>

          {/* Search + View Mode + Edge Clutter Controls */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex-1 min-w-[180px]">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 tn-text-faint" />
              <input
                type="text"
                value={search}
                onFocus={() => setSearchFocused(true)}
                onBlur={() => setTimeout(() => setSearchFocused(false), 160)}
                onChange={e => { setSearch(e.target.value); setSearchFocused(true); }}
                onKeyDown={e => {
                  if (e.key === 'Enter' && searchMatches.length > 0) {
                    e.preventDefault(); selectAndZoom(searchMatches[0]);
                  }
                }}
                placeholder="Search @handle to focus & trace connections…"
                className="w-full rounded-xl py-1.5 pl-8 pr-3 text-xs tn-subtle tn-text-main focus:outline-none focus:ring-2 focus:ring-teal-400"
              />
              {searchFocused && searchMatches.length > 0 && (
                <div className="absolute left-0 top-9 z-30 w-72 rounded-2xl tn-card shadow-2xl p-1.5">
                  {searchMatches.map(m => (
                    <button
                      key={m.id}
                      type="button"
                      onMouseDown={() => selectAndZoom(m)}
                      className="flex w-full items-center justify-between rounded-xl px-3 py-2 text-xs hover:bg-teal-500/10 cursor-pointer"
                    >
                      <span className="font-mono font-semibold tn-text-main">{m.handle}</span>
                      <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold border ${roleBadgeClass(m.predicted_role)}`}>
                        {roleLabel(m.predicted_role)}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <button
              type="button"
              onClick={() => setLayoutMode(m => (m === 'clustered' ? 'spring' : 'clustered'))}
              className="rounded-xl px-3 py-1.5 text-xs font-semibold tn-pill tn-text-main hover:border-teal-400 cursor-pointer"
              title="Switch between Organized Ring Groups and Raw Spring Topology"
            >
              {layoutMode === 'clustered' ? 'View: Cluster Map' : 'View: Spring Topology'}
            </button>

            <button
              type="button"
              onClick={() => setShowAllEdges(s => !s)}
              className={`inline-flex items-center gap-1 rounded-xl px-3 py-1.5 text-xs font-semibold cursor-pointer ${
                showAllEdges ? 'bg-slate-700 text-white' : 'tn-pill tn-text-muted hover:border-teal-400'
              }`}
              title="Toggle background organic follow links"
            >
              {showAllEdges ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              {showAllEdges ? 'All follow links ON' : 'Clean links'}
            </button>

            <div className="inline-flex items-center gap-1">
              <button type="button" onClick={() => { const c = cyRef.current; if (c) c.zoom(c.zoom() * 1.25); }}
                className="rounded-lg p-1.5 tn-pill tn-text-main cursor-pointer" title="Zoom in">
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button type="button" onClick={() => { const c = cyRef.current; if (c) c.zoom(c.zoom() * 0.8); }}
                className="rounded-lg p-1.5 tn-pill tn-text-main cursor-pointer" title="Zoom out">
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => { setFocusGroup('all'); setSelected(null); setSearch(''); cyRef.current?.fit(undefined, 28); }}
                className="inline-flex items-center gap-1 rounded-xl px-2.5 py-1.5 text-xs font-medium tn-pill tn-text-main hover:opacity-80 cursor-pointer"
              >
                <Maximize2 className="h-3.5 w-3.5" /> Fit
              </button>
            </div>
          </div>

          {/* Canvas */}
          <div className="relative h-[560px] w-full rounded-2xl tn-subtle overflow-hidden">
            {loading && (
              <div className="absolute inset-0 z-10 grid place-items-center text-xs tn-text-muted">
                Loading network graph…
              </div>
            )}
            {!loading && !network && (
              <div className="absolute inset-0 z-10 grid place-items-center text-xs tn-text-muted">
                No network data yet.
              </div>
            )}
            {selected && (
              <div className="absolute left-3 top-3 z-20 inline-flex items-center gap-2 rounded-full bg-teal-600 px-3 py-1 text-[11px] font-semibold text-white shadow">
                Showing direct connections for {selected.handle}
                <button type="button" onClick={() => setSelected(null)} className="hover:opacity-75 cursor-pointer">×</button>
              </div>
            )}
            <div ref={cyContainerRef} className="h-full w-full" />
          </div>

          {/* Clear Legend */}
          <div className="flex flex-wrap gap-x-5 gap-y-2 pt-1">
            <LegendItem color="#f43f5e" label="Bot Ring #1 (square)" shape="rounded-sm" />
            <LegendItem color="#f97316" label="Bot Ring #2 (square)" shape="rounded-sm" />
            <LegendItem color="#8b5cf6" label="Bot Ring #3 (square)" shape="rounded-sm" />
            <LegendItem color="#ec4899" label="Bot Ring #4 (square)" shape="rounded-sm" />
            <LegendItem color="#eab308" label="Impersonator (star)" />
            <LegendItem color="#ef4444" label="Bot Handler Bridge (diamond)" shape="rotate-45 rounded-xs" />
            <LegendItem color="#10b981" label="Benign Bridge (diamond)" shape="rotate-45 rounded-xs" />
            <LegendItem color="#0d9488" label="Organic account (circle)" />
            <span className="flex items-center gap-1.5 text-[11px] tn-text-muted">
              <span className="inline-block h-0.5 w-6 shrink-0 border-t-2 border-dashed border-rose-500" />
              Coordinated bot link
            </span>
            <span className="flex items-center gap-1.5 text-[11px] tn-text-muted">
              <span className="inline-block h-0.5 w-6 shrink-0 bg-slate-400" />
              Follow link
            </span>
          </div>
        </div>

        {/* Account Inspector */}
        <div className="lg:col-span-4 rounded-2xl tn-card p-5 flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold tn-text-main">Account Inspector</h2>
            {selected && (
              <button type="button" onClick={() => setSelected(null)} className="text-xs tn-text-faint hover:tn-text-main cursor-pointer">
                Clear
              </button>
            )}
          </div>

          {!selected ? (
            <div className="flex flex-col items-center justify-center flex-1 py-10 text-center space-y-3">
              <Users className="h-10 w-10 tn-text-faint" />
              <div>
                <p className="text-sm font-semibold tn-text-main">Click any node or choose a Ring filter</p>
                <p className="text-xs tn-text-faint mt-1 max-w-[230px] mx-auto leading-relaxed">
                  Selecting an account isolates its 1-hop neighbors on the map and shows full forensic scores, bio, and evidence provenance here.
                </p>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-start gap-3">
                {selected.avatar_url ? (
                  <img src={selected.avatar_url} alt={selected.handle}
                    className="h-14 w-14 rounded-full border-2 border-teal-400 object-cover shrink-0" />
                ) : (
                  <div className="h-14 w-14 rounded-full tn-subtle grid place-items-center shrink-0">
                    <User className="h-6 w-6 tn-text-faint" />
                  </div>
                )}
                <div className="min-w-0">
                  <div className="text-sm font-bold tn-text-main truncate">{selected.display_name}</div>
                  <div className="text-xs font-mono tn-text-muted truncate">{selected.handle}</div>
                  <span className={`mt-1.5 inline-block rounded-full px-2.5 py-0.5 text-[10px] font-bold border ${roleBadgeClass(selected.predicted_role)}`}>
                    {roleLabel(selected.predicted_role)}
                  </span>
                </div>
              </div>

              {selected.bio && (
                <p className="text-xs tn-text-muted leading-relaxed rounded-xl tn-subtle px-3 py-2.5">
                  {selected.bio}
                </p>
              )}

              <div className="grid grid-cols-2 gap-2 text-[11px]">
                {[
                  ['Followers', selected.followers.toLocaleString()],
                  ['Following', selected.following.toLocaleString()],
                  ['Cluster',   selected.predicted_cluster_id >= 0 ? `Bot Ring #${selected.predicted_cluster_id + 1}` : 'None (Organic)'],
                  ['Ground truth', selected.true_is_bot ? 'Bot / Coordinated' : 'Organic'],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-xl tn-subtle px-3 py-2.5">
                    <div className="tn-text-faint">{k}</div>
                    <div className="font-bold tn-text-main mt-0.5">{v}</div>
                  </div>
                ))}
              </div>

              <div className="space-y-2.5">
                <ScoreBar label="Coordination score" value={selected.coordination_score}
                  color={selected.coordination_score > 0.5 ? '#f43f5e' : '#059669'} />
                <ScoreBar label="GNN (network pattern)" value={selected.gnn_score}       color="#6366f1" />
                <ScoreBar label="NLP (comment pattern)" value={selected.nlp_score}       color="#0ea5e9" />
                <ScoreBar label="Avatar similarity"      value={selected.avatar_max_sim}  color="#f59e0b" />
              </div>

              <div className={`rounded-xl border p-3 text-xs ${
                selected.predicted_is_bot
                  ? 'border-rose-200 bg-rose-50 text-rose-800'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-800'
              }`}>
                {selected.predicted_is_bot ? (
                  <><strong>⚠ Flagged as bot.</strong> Coordination score: {pct(selected.coordination_score)}</>
                ) : (
                  <><strong>✓ Looks organic.</strong> No significant bot signals detected.</>
                )}
              </div>

              <div className="rounded-xl border-l-4 border-teal-500 bg-teal-50/70 px-3 py-2.5">
                <div className="text-[11px] font-bold text-teal-800 mb-1">Evidence trail</div>
                <div className="text-[11px] text-teal-700 leading-relaxed">{selected.provenance}</div>
              </div>
            </div>
          )}
        </div>
      </div>

    </div>
  );
};
