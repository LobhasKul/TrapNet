export type TabId = 'overview' | 'accuracy' | 'investigate' | 'datasets' | 'network' | 'forensics' | 'generator';

export interface ImageForensicsReport {
  files: Array<{
    filename: string;
    format?: string;
    dimensions?: string;
    bytes?: number;
    sha256_short?: string;
    dhash?: string;
    exif_present: boolean;
    device?: string | null;
    software?: string | null;
    captured_at?: string | null;
    gps_coordinates?: { lat: number; lon: number } | null;
    gps_status?: string;
    error?: string;
  }>;
  locale_clues: {
    phone_country_clues: string[];
    currency_locale_clues: string[];
    timestamp_clues: string[];
    location_clues?: string[];
    inferred_region?: string;
  };
  privacy_bounds: Array<{
    signal: string;
    extractable: string;
    detail: string;
  }>;
}

export interface HeaderNetworkAudit {
  headers_provided: boolean;
  relay_ips: Array<{ ip: string; scope: string }>;
  x_originating_ip: string;
  return_path: string;
  auth_results: {
    spf: string;
    dkim: string;
    dmarc: string;
  };
  sender_domain_resolved_ips: string[];
  server_geolocation?: Array<{ ip: string; location: string; isp: string }>;
}

export interface EmailAnalysisResult {
  sender_email: string;
  display_name: string;
  subject: string;
  verdict: {
    safety: 'SAFE' | 'CAUTION' | 'UNSAFE' | 'UNVERIFIED';
    quality: string;
    threat_type: string;
    risk_score: number;
  };
  sender_audit: {
    local_part: string;
    domain: string;
    is_free_provider: boolean;
    is_disposable: boolean;
    dns_resolves: boolean;
    spoofed_brand: string | null;
    spoof_reason: string;
    sender_risk: number;
  };
  content_signals: {
    urgency_hits: number;
    financial_bait_hits: number;
    content_fraud_score: number;
    nlp_template_score: number;
  };
  urls_audited: Array<{
    url: string;
    host: string;
    risk_score: number;
    flags: string[];
    suspicious: boolean;
  }>;
  ocr_layouts_used: string[];
  findings: string[];
  header_network_audit?: HeaderNetworkAudit;
  image_forensics?: ImageForensicsReport;
}

export interface ProfileAnalysisResult {
  input_url: string;
  platform: string;
  handle: string;
  display_name: string;
  bio: string;
  join_date: string;
  avatar_url: string;
  data_source: string;
  access_notice: string | null;
  verdict: {
    safety: 'SAFE' | 'CAUTION' | 'UNSAFE' | 'UNVERIFIED';
    quality: string;
    identity_type: string;
    risk_score: number;
    confidence: number;
  };
  stats: {
    followers: number;
    following: number;
    follower_following_ratio: number;
    posts_count: number;
    follow_farm_risk: number;
    handle_anomaly_score: number;
    bio_promo_risk: number;
  };
  content_analysis: {
    content_count: number;
    suspicious_count: number;
    mean_bot_score: number;
    repetition_score: number;
    ai_pattern_score: number;
    items: Array<{
      text: string;
      bot_score: number;
      promo_signal: number;
      flagged: number;
    }>;
  };
  impersonation_match: {
    target_account: string;
    target_handle: string;
    target_followers: number;
    handle_similarity: number;
    avatar_similarity: number;
  } | null;
  ocr_layouts_used: string[];
  findings: string[];
  image_forensics?: ImageForensicsReport;
  is_likely_private_or_gated?: boolean;
}

export interface BinaryMetric {
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
}

export interface LadderLevel {
  description: string;
  total_bot_comments: number;
  detected_bot_comments: number;
  recall: number;
  f1_vs_organic: number;
  precision_vs_organic: number;
}

export interface EvaluationReport {
  cluster_detection: {
    overall_bot_accounts: BinaryMetric;
    heldout_test_accounts: BinaryMetric;
    ari_all_accounts: number;
    nmi_all_accounts: number;
    ari_bot_clusters: number;
    nmi_bot_clusters: number;
    clusters_discovered: number;
    true_bot_clusters: number;
  };
  coordinated_account_count: {
    predicted: number;
    true: number;
    absolute_error: number;
    relative_error_pct: number;
  };
  bridge_detection: BinaryMetric & {
    true_bridge_count: number;
    predicted_bridge_count: number;
    exact_type_matches: number;
  };
  impersonation_detection: {
    pair_precision: number;
    pair_recall: number;
    pair_f1: number;
    account_accuracy: number;
    exact_pairs_found: number;
    true_pairs: number;
    avatar_match_precision: number;
    avatar_match_recall: number;
  };
  comment_classification: {
    overall: BinaryMetric;
    heldout_test: BinaryMetric;
    predicted_suspicious_count: number;
    true_suspicious_count: number;
  };
  adversarial_difficulty_ladder: Record<string, LadderLevel>;
  provenance_verification: {
    total_cards: number;
    ground_truth_verified_cards: number;
    provenance_precision: number;
  };
  ocr_benchmark?: {
    test_post_screenshots_evaluated: number;
    test_profile_screenshots_evaluated: number;
    post_comment_extraction_recall: number;
    post_comment_text_similarity: number;
    post_engagement_count_accuracy: number;
    profile_handle_accuracy: number;
    profile_followers_accuracy: number;
  };
  unseen_world_zero_shot_benchmark?: EvaluationReport;
}

export interface ClusterSummary {
  cluster_id: number;
  size: number;
  members: string[];
  manipulation_confidence: number;
  mean_coordination_score: number;
  intra_cluster_density: number;
  avatar_reuse_fraction: number;
  temporal_burst_fraction: number;
}

export interface ImpersonatorMatch {
  impersonator: string;
  impersonator_handle: string;
  target: string;
  target_handle: string;
  confidence: number;
  handle_similarity: number;
  display_name_similarity: number;
  avatar_similarity: number;
  impersonator_avatar?: string;
  target_avatar?: string;
  impersonator_followers?: number;
  target_followers?: number;
  impersonator_display_name?: string;
  target_display_name?: string;
}

export interface BridgeAccount {
  account_id: string;
  handle: string;
  bridge_type: string;
  participation_coeff: number;
  second_community_reciprocal_links: number;
  betweenness: number;
  coordination_score: number;
  connected_communities: string[];
}

export interface ProvenanceCard {
  account_id: string;
  handle: string;
  role: string;
  coordination_score: number;
  predicted_cluster_id: number;
  evidence_items: string[];
  summary: string;
  linked_peers: string[];
  follow_in_degree: number;
  follow_out_degree: number;
}

export interface ScreenshotAnalysisResult {
  screenshots: Array<{
    filename: string;
    layout_type: string;
    image_size: number[];
    post_author: string;
    post_text: string;
    counts: Record<string, number>;
    profile?: { display_name: string; handle: string; bio: string } | null;
    ocr_lines_count: number;
    preview_url?: string;
  }>;
  extracted_comments: Array<{
    screenshot_index: number;
    screenshot_name: string;
    handle: string;
    account_id: string;
    text: string;
    rel_time: string;
    rel_seconds: number;
    target_post: string;
    ocr_confidence: number;
    bbox: number[];
    suspicious_score: number;
    is_suspicious: number;
    max_similarity: number;
  }>;
  clusters: ClusterSummary[];
  impersonators: ImpersonatorMatch[];
  bridges: BridgeAccount[];
  provenance_cards: ProvenanceCard[];
  graph: {
    nodes: Array<{
      id: string;
      label: string;
      kind: 'account' | 'post';
      coordination_score: number;
      is_flagged: number;
      cluster_id: number;
      comment_count?: number;
    }>;
    edges: Array<{
      source: string;
      target: string;
      type: string;
      weight: number;
    }>;
  };
  summary: {
    accounts_extracted: number;
    comments_extracted: number;
    suspicious_comments: number;
    flagged_accounts: number;
    clusters_found: number;
  };
  forensics?: ImageForensicsReport;
}

export interface CrossPlatformEntry {
  platform: string;
  detected_layouts: string[];
  screenshots_count: number;
  comments_extracted: number;
  true_comments: number;
  predicted_suspicious: number;
  true_suspicious: number;
  precision: number;
  recall: number;
  f1: number;
  clusters_found: number;
  sample_attack_image: string;
  sample_organic_image: string;
}

export interface Track2Evaluation {
  modality_ablation: {
    test_accounts_count: number;
    test_bot_count: number;
    vision_only: BinaryMetric;
    nlp_only: BinaryMetric;
    graph_only: BinaryMetric;
    multimodal_fusion: BinaryMetric;
  };
  visual_degradation_stress_test: Array<{
    tier: string;
    ocr_comment_recall: number;
    ocr_text_similarity: number;
    avatar_embedding_cosine: number;
  }>;
  mutation_sanity_check: {
    clean_bot_f1: number;
    mutated_inverted_bot_f1: number;
    clean_impersonation_f1: number;
    mutated_empty_impersonation_f1: number;
    mutation_caught: boolean;
  };
}

export interface LiveInvestigationEvent {
  event_id: string;
  created_at: string;
  kind: 'screenshot' | 'profile' | 'email';
  target: string;
  verdict: 'SAFE' | 'CAUTION' | 'UNSAFE' | 'UNVERIFIED';
  risk_score: number;
  accounts_scanned: number;
  flagged_accounts: number;
  comments_scanned: number;
  suspicious_comments: number;
  clusters_found: number;
  human_verified: number | null;
}

export interface LiveInvestigationSummary {
  total_scans: number;
  screenshot_scans: number;
  profile_scans: number;
  email_scans: number;
  verdict_counts: { SAFE: number; CAUTION: number; UNSAFE: number; UNVERIFIED: number };
  totals: {
    accounts_scanned: number;
    flagged_accounts: number;
    comments_scanned: number;
    suspicious_comments: number;
    clusters_found: number;
  };
  mean_risk_score: number;
  verified_feedback_count: number;
  verified_correct_count: number;
  live_human_accuracy: number | null;
  by_tool: Array<{ tool: string; SAFE: number; CAUTION: number; UNSAFE: number; total: number }>;
  recent_events: LiveInvestigationEvent[];
}

export interface OverviewResponse {
  report: EvaluationReport;
  clusters: ClusterSummary[];
  impersonators: ImpersonatorMatch[];
  bridges: BridgeAccount[];
  provenance_cards: ProvenanceCard[];
  instagram_sample_analysis: ScreenshotAnalysisResult | null;
  cross_platform_benchmark?: Record<string, CrossPlatformEntry> | null;
  track2_evaluation?: Track2Evaluation | null;
  live_investigations?: LiveInvestigationSummary;
}

export interface SampleItem {
  id: string;
  label: string;
  category: string;
  url: string;
  path: string;
}

export interface NetworkNode {
  id: string;
  handle: string;
  display_name: string;
  bio: string;
  followers: number;
  following: number;
  avatar_url: string;
  x: number;
  y: number;
  coordination_score: number;
  gnn_score: number;
  nlp_score: number;
  avatar_max_sim: number;
  predicted_is_bot: number;
  predicted_cluster_id: number;
  predicted_role: string;
  true_is_bot: number;
  true_cluster_id: number;
  provenance: string;
}

export interface NetworkResponse {
  nodes: NetworkNode[];
  edges: Array<{ source: string; target: string; is_coordination: number }>;
}

export interface CommentRecord {
  comment_id: string;
  post_id: string;
  author_id: string;
  handle: string;
  text: string;
  split: string;
  suspicious_score: number;
  predicted_suspicious: number;
  max_similarity: number;
  true_suspicious: number;
  difficulty_level: number;
  true_cluster_id: number;
}
