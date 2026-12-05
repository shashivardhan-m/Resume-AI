import React from 'react';
import { Quote, Target, Lightbulb, CheckCircle2, Sparkles } from 'lucide-react';
import ConfidenceBadge from './ConfidenceBadge';
import { cn } from '../../lib/utils';

function MatchRow({ m }) {
  const exact = m.match_type === 'exact';
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className={cn(
            'flex h-6 w-6 items-center justify-center rounded-md',
            exact ? 'bg-emerald-50 text-emerald-600' : 'bg-brand-50 text-brand-600',
          )}>
            {exact ? <CheckCircle2 className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
          </span>
          <span className="text-sm font-semibold text-slate-900">{m.skill}</span>
        </div>
        <ConfidenceBadge matchType={m.match_type} confidence={m.confidence} meaning={m.confidence_meaning} />
      </div>

      <dl className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
        <div className="rounded-lg bg-slate-50 p-2.5">
          <dt className="flex items-center gap-1 text-[11px] font-medium uppercase tracking-wide text-slate-400">
            <Quote className="h-3 w-3" /> Resume evidence
          </dt>
          <dd className="mt-0.5 text-slate-700">{m.resume_evidence || '—'}</dd>
        </div>
        <div className="rounded-lg bg-slate-50 p-2.5">
          <dt className="flex items-center gap-1 text-[11px] font-medium uppercase tracking-wide text-slate-400">
            <Target className="h-3 w-3" /> JD requirement
          </dt>
          <dd className="mt-0.5 text-slate-700">{m.jd_requirement || '—'}</dd>
        </div>
      </dl>

      {m.why_it_matters && (
        <p className="mt-2.5 text-xs text-slate-500">{m.why_it_matters}</p>
      )}
      {m.how_to_improve && (
        <p className="mt-1.5 flex items-start gap-1.5 text-xs text-slate-600">
          <Lightbulb className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-500" />
          {m.how_to_improve}
        </p>
      )}
    </div>
  );
}

export default function SkillMatchMatrix({ matches = [], semanticMatches = [] }) {
  const all = [...matches, ...semanticMatches];
  if (!all.length) return null;
  return (
    <div className="grid gap-3">
      {all.map((m) => (
        <MatchRow key={`${m.match_type}-${m.skill}`} m={m} />
      ))}
    </div>
  );
}