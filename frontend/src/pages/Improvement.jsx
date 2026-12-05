import React, { useMemo, useState } from 'react';
import {
  ArrowLeft, Check, Copy, Download, FileText, RotateCcw, Sparkles, ThumbsDown, ThumbsUp, X,
} from 'lucide-react';
import { useApp } from '../state/AppContext';
import {
  Badge, Button, Card, CardContent, CardHeader, CardTitle, Chip, EmptyState, IconButton,
} from '../components/ui';
import { cn, downloadText } from '../lib/utils';

export default function Improvement() {
  const { result, navigate, pushToast } = useApp();
  const [decisions, setDecisions] = useState({});

  const bullets = result?.bullet_rewrites || [];

  const acceptedCount = useMemo(
    () => Object.values(decisions).filter((d) => d === 'accepted').length,
    [decisions],
  );

  if (!result || bullets.length === 0) {
    return (
      <EmptyState
        icon={Sparkles}
        title="No bullet suggestions"
        description="Run an analysis to get evidence-backed bullet rewrites you can accept or reject."
        action={<Button icon={Sparkles} onClick={() => navigate('analyze')}>New analysis</Button>}
      />
    );
  }

  const decide = (i, value) => setDecisions((prev) => ({ ...prev, [i]: prev[i] === value ? undefined : value }));

  const copy = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      pushToast('Copied to clipboard.', 'success');
    } catch {
      pushToast('Copy failed — select the text manually.', 'error');
    }
  };

  const buildReport = () => {
    const lines = [];
    lines.push(`# Resume improvement report`);
    lines.push('');
    lines.push(`- Resume: ${result.file_name || 'resume'}`);
    if (result.created_at) lines.push(`- Date: ${result.created_at}`);
    lines.push(`- Overall job match: ${result.overall_score ?? '—'}/100`);
    if (result.ats_score != null) lines.push(`- ATS keyword: ${Math.round(result.ats_score)}%`);
    if (result.semantic_match != null) lines.push(`- Semantic: ${Math.round(result.semantic_match)}%`);
    lines.push('');
    lines.push(`## Recruiter summary`);
    lines.push(result.summary || '—');
    const gaps = result.skill_gaps || {};
    if (gaps.matched_skills?.length) lines.push(`\nMatched skills: ${gaps.matched_skills.join(', ')}`);
    if (gaps.missing_skills?.length) lines.push(`Missing skills: ${gaps.missing_skills.join(', ')}`);
    lines.push('');
    lines.push(`## Bullet improvements`);
    bullets.forEach((b, i) => {
      const d = decisions[i] || 'pending';
      lines.push('');
      lines.push(`### ${i + 1}. [${d}]`);
      lines.push(`**Original:** ${b.original}`);
      lines.push(`**Suggested:** ${b.rewrite}`);
      if (b.suggested_action_verbs?.length) lines.push(`**Action verbs:** ${b.suggested_action_verbs.join(', ')}`);
      if (b.metric_to_measure) lines.push(`**Measure:** ${b.metric_to_measure}`);
      lines.push(`**Why:** ${b.reason}`);
    });
    lines.push('');
    lines.push('---');
    lines.push('Scores are heuristic job-suitability signals, not a real ATS score or hiring decision. Verify all suggested claims; never add unverified achievements.');
    return lines.join('\n');
  };

  const download = () => {
    downloadText('resume-improvement-report.md', buildReport());
    pushToast('Report downloaded.', 'success');
  };

  const reset = () => setDecisions({});

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <IconButton icon={ArrowLeft} label="Back to results" onClick={() => navigate('results')} />
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Resume improvement</h2>
            <p className="text-xs text-slate-400">{acceptedCount} accepted · {bullets.length} suggestions</p>
          </div>
        </div>
        <div className="flex gap-2">
          <Button variant="secondary" icon={RotateCcw} onClick={reset}>Reset</Button>
          <Button icon={Download} onClick={download}>Download report</Button>
        </div>
      </div>

      <div className="space-y-4">
        {bullets.map((b, i) => {
          const decision = decisions[i];
          return (
            <Card key={i} className={cn('p-5 transition-shadow', decision === 'accepted' && 'ring-2 ring-emerald-300', decision === 'rejected' && 'opacity-70')}>
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Badge tone="slate">#{i + 1}</Badge>
                  {b.section && <Chip tone="accent">{b.section}</Chip>}
                  {decision && (
                    <Badge tone={decision === 'accepted' ? 'emerald' : 'rose'}>
                      {decision === 'accepted' ? 'Accepted' : 'Rejected'}
                    </Badge>
                  )}
                </div>
                <div className="flex gap-1">
                  <IconButton icon={Copy} label="Copy suggestion" onClick={() => copy(b.rewrite)} />
                  <IconButton
                    icon={ThumbsUp}
                    label="Accept"
                    onClick={() => decide(i, 'accepted')}
                    className={decision === 'accepted' ? 'bg-emerald-50 text-emerald-600' : ''}
                  />
                  <IconButton
                    icon={ThumbsDown}
                    label="Reject"
                    onClick={() => decide(i, 'rejected')}
                    className={decision === 'rejected' ? 'bg-rose-50 text-rose-600' : ''}
                  />
                </div>
              </div>

              <div className="mt-4 grid gap-4 md:grid-cols-2">
                <div className="rounded-xl bg-slate-50 p-3">
                  <p className="mb-1 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400"><X className="h-3.5 w-3.5" /> Original</p>
                  <p className="text-sm text-slate-600">{b.original}</p>
                  {b.evidence && b.evidence !== b.original && (
                    <p className="mt-2 text-[11px] text-slate-400">Evidence: {b.evidence}</p>
                  )}
                </div>
                <div className="rounded-xl bg-emerald-50/60 p-3">
                  <p className="mb-1 flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide text-emerald-600"><Check className="h-3.5 w-3.5" /> Suggested</p>
                  <p className="text-sm text-slate-700">{b.rewrite}</p>
                  {b.suggested_action_verbs?.length > 0 && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {b.suggested_action_verbs.map((v) => <Chip key={v} tone="emerald">{v}</Chip>)}
                    </div>
                  )}
                  {b.metric_to_measure && (
                    <p className="mt-2 text-[11px] text-emerald-700"><strong>Measure:</strong> {b.metric_to_measure}</p>
                  )}
                </div>
              </div>

              <p className="mt-3 flex items-start gap-1.5 text-xs text-slate-500">
                <FileText className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {b.reason}
              </p>
            </Card>
          );
        })}
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500">
        Suggestions are templates. Only add details you can verify — never invent metrics, employers, or qualifications.
      </div>
    </div>
  );
}