import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ExternalLink,
  Loader2,
  MailWarning,
  ShieldAlert,
  ShieldCheck,
  UploadCloud,
} from 'lucide-react';
import type { EmailAnalysisResult } from '../types';

interface EmailPreset {
  label: string;
  tag: string;
  sender_email: string;
  display_name: string;
  subject: string;
  body: string;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

export const EmailAnalyzerTab: React.FC = () => {
  const [senderEmail, setSenderEmail] = useState('security-alert@paypa1-verify.xyz');
  const [displayName, setDisplayName] = useState('PayPal Security Team');
  const [subject, setSubject] = useState('URGENT: Your account is suspended within 24 hours');
  const [body, setBody] = useState(
    'Action required immediately. Unauthorized login detected. Verify your identity and confirm your password at http://paypa1-verify.xyz/login to prevent account lock.'
  );
  const [files, setFiles] = useState<File[]>([]);
  const [presets, setPresets] = useState<EmailPreset[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [report, setReport] = useState<EmailAnalysisResult | null>(null);

  useEffect(() => {
    fetch('/api/email-presets')
      .then((r) => r.json())
      .then((d) => setPresets(d.presets || []))
      .catch(() => {});
  }, []);

  const runAnalysis = async (override?: Partial<EmailPreset>) => {
    const se = (override?.sender_email ?? senderEmail).trim();
    const dn = (override?.display_name ?? displayName).trim();
    const subj = (override?.subject ?? subject).trim();
    const bd = (override?.body ?? body).trim();

    if (!se && !subj && !bd && files.length === 0) {
      setError('Enter sender email, subject/body, or upload an email screenshot.');
      return;
    }

    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append('sender_email', se);
      fd.append('display_name', dn);
      fd.append('subject', subj);
      fd.append('body', bd);
      if (!override) {
        files.forEach((f) => fd.append('files', f));
      }

      const res = await fetch('/api/analyze-email', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Email analysis failed');
      setReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error');
    } finally {
      setLoading(false);
    }
  };

  const handleExport = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const u = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = u;
    a.download = `trapnet_email_audit_${report.sender_audit.domain || 'message'}.json`;
    a.click();
    URL.revokeObjectURL(u);
  };

  const safetyStyle = (s: EmailAnalysisResult['verdict']['safety']) => {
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
            Email Fraud, Phishing &amp; Brand Spoofing Detector
          </h2>
          <p className="text-xs tn-text-muted">
            Paste any suspicious email (sender address, subject, message body, or upload an inbox screenshot for RapidOCR). TrapNet audits lookalike brand domains, free-webmail spoofing, urgent coercion, financial/crypto baits, and embedded phishing URLs.
          </p>
        </div>

        {presets.length > 0 && (
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold uppercase tn-text-muted">Quick Test Emails:</span>
            {presets.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => {
                  setSenderEmail(p.sender_email);
                  setDisplayName(p.display_name);
                  setSubject(p.subject);
                  setBody(p.body);
                  setFiles([]);
                  runAnalysis(p);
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

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <label className="text-xs tn-text-muted">
            Sender Email Address
            <input
              type="text"
              value={senderEmail}
              onChange={(e) => setSenderEmail(e.target.value)}
              placeholder="e.g. alert@paypa1-verify.xyz"
              className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
            />
          </label>
          <label className="text-xs tn-text-muted">
            Sender Display Name
            <input
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              placeholder="e.g. PayPal Security Team"
              className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
            />
          </label>
          <label className="text-xs tn-text-muted">
            Optional Email Screenshot (OCR)
            <div className="mt-1 flex items-center gap-2">
              <label className="inline-flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold tn-pill tn-text-main">
                <UploadCloud className="h-4 w-4 text-teal-600" />
                {files.length ? `${files.length} screenshot(s)` : 'Upload Email Screenshot'}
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

        <label className="block text-xs tn-text-muted">
          Subject Line
          <input
            type="text"
            value={subject}
            onChange={(e) => setSubject(e.target.value)}
            placeholder="Email subject..."
            className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
          />
        </label>

        <label className="block text-xs tn-text-muted">
          Email Content / Body &amp; Links
          <textarea
            rows={4}
            value={body}
            onChange={(e) => setBody(e.target.value)}
            placeholder="Paste full email text & links..."
            className="mt-1 w-full rounded-lg px-3 py-2 tn-subtle tn-text-main focus:border-teal-500 focus:outline-none"
          />
        </label>

        <div className="flex flex-wrap items-center justify-between gap-3">
          {error ? (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-500">
              {error}
            </div>
          ) : (
            <div />
          )}
          <button
            type="button"
            disabled={loading}
            onClick={() => runAnalysis()}
            className="inline-flex items-center gap-2 rounded-lg bg-teal-600 px-5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <MailWarning className="h-4 w-4" />}
            {loading ? 'Analyzing Email...' : 'Check Email Safety'}
          </button>
        </div>
      </div>

      {report && (
        <div className="space-y-5">
          <div className="rounded-xl p-5 tn-card">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-lg font-extrabold tn-text-main">{report.display_name}</h3>
                  <span className="font-mono text-xs tn-text-muted">&lt;{report.sender_email}&gt;</span>
                </div>
                <p className="mt-0.5 text-xs font-medium tn-text-main">Subject: {report.subject}</p>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <div className={`rounded-xl border px-3.5 py-2 text-center ${safetyStyle(report.verdict.safety)}`}>
                  <div className="text-[10px] font-bold uppercase tracking-wider">Email Verdict</div>
                  <div className="text-sm font-extrabold">
                    {report.verdict.safety} &middot; {report.verdict.quality}
                  </div>
                </div>
                <div className="rounded-xl px-3.5 py-2 text-center tn-subtle">
                  <div className="text-[10px] font-bold uppercase tracking-wider tn-text-muted">Threat Type</div>
                  <div className="mt-0.5 flex items-center gap-1 text-sm font-extrabold tn-text-main">
                    {report.verdict.safety === 'SAFE' ? (
                      <ShieldCheck className="h-4 w-4 text-emerald-500" />
                    ) : (
                      <ShieldAlert className="h-4 w-4 text-rose-500" />
                    )}
                    {report.verdict.threat_type}
                  </div>
                </div>
                <div className="rounded-xl px-3.5 py-2 text-center tn-subtle">
                  <div className="text-[10px] font-bold uppercase tracking-wider tn-text-muted">Fraud Risk</div>
                  <div className="text-sm font-extrabold text-rose-500">{pct(report.verdict.risk_score)}</div>
                </div>
                <button
                  type="button"
                  onClick={handleExport}
                  className="inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold tn-pill tn-text-main cursor-pointer"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export JSON
                </button>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3.5 md:grid-cols-4">
            <div className="rounded-xl p-4 tn-card">
              <div className="text-[11px] font-semibold uppercase tn-text-muted">Sender Domain Risk</div>
              <div className="mt-1 text-2xl font-extrabold text-rose-500">
                {pct(report.sender_audit.sender_risk)}
              </div>
              <div className="text-[11px] tn-text-muted">
                Domain: {report.sender_audit.domain || 'unknown'}
              </div>
            </div>
            <div className="rounded-xl p-4 tn-card">
              <div className="text-[11px] font-semibold uppercase tn-text-muted">Urgency Coercion</div>
              <div className="mt-1 text-2xl font-extrabold text-amber-500">
                {report.content_signals.urgency_hits}
              </div>
              <div className="text-[11px] tn-text-muted">Urgency / lock signals</div>
            </div>
            <div className="rounded-xl p-4 tn-card">
              <div className="text-[11px] font-semibold uppercase tn-text-muted">Financial / Bait Signals</div>
              <div className="mt-1 text-2xl font-extrabold text-indigo-500">
                {report.content_signals.financial_bait_hits}
              </div>
              <div className="text-[11px] tn-text-muted">OTP / KYC / Crypto / Bonus</div>
            </div>
            <div className="rounded-xl p-4 tn-card">
              <div className="text-[11px] font-semibold uppercase tn-text-muted">Links Flagged</div>
              <div className="mt-1 text-2xl font-extrabold tn-text-main">
                {report.urls_audited.filter((u) => u.suspicious).length} / {report.urls_audited.length}
              </div>
              <div className="text-[11px] tn-text-muted">DNS active: {String(report.sender_audit.dns_resolves)}</div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-xl p-5 tn-card space-y-2.5">
              <h3 className="text-sm font-bold tn-text-main">Forensic Findings &amp; Spoof Checks</h3>
              {report.findings.map((f, i) => (
                <div key={i} className="flex items-start gap-2 rounded-lg p-2.5 text-xs tn-subtle">
                  {report.verdict.safety === 'SAFE' ? (
                    <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                  ) : (
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500" />
                  )}
                  <span className="tn-text-main">{f}</span>
                </div>
              ))}
            </div>

            <div className="rounded-xl p-5 tn-card space-y-2.5">
              <h3 className="text-sm font-bold tn-text-main">
                Embedded Link Audit ({report.urls_audited.length} URL{report.urls_audited.length === 1 ? '' : 's'})
              </h3>
              {report.urls_audited.length === 0 ? (
                <p className="text-xs tn-text-muted">No URLs found inside this email.</p>
              ) : (
                <div className="space-y-2">
                  {report.urls_audited.map((u, idx) => (
                    <div key={idx} className="rounded-lg p-3 text-xs tn-subtle space-y-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1 font-mono font-semibold tn-text-main break-all">
                          <ExternalLink className="h-3 w-3 shrink-0" />
                          {u.url}
                        </span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                            u.suspicious ? 'bg-rose-500/15 text-rose-500' : 'bg-emerald-500/15 text-emerald-600'
                          }`}
                        >
                          {u.suspicious ? `SUSPICIOUS ${pct(u.risk_score)}` : 'CLEAN'}
                        </span>
                      </div>
                      {u.flags.length > 0 && (
                        <div className="text-[11px] text-rose-500">Flags: {u.flags.join(' · ')}</div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
