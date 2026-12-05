import React from 'react';
import { Sigma, Cpu } from 'lucide-react';
import { Bar, Badge } from '../ui';
import ProvenanceBadge from './ProvenanceBadge';
import { cn, clamp } from '../../lib/utils';

const LABELS = {
  keyword: 'Keyword overlap (TF-IDF cosine)',
  skill: 'Exact skill coverage',
  semantic: 'Semantic similarity (embeddings)',
  experience: 'Experience / qualification match',
};

function fmt(v) {
  return v == null ? '—' : `${Math.round(v)}`;
}

export default function ScoreBreakdown({
  overall,
  overallSource = 'measured',
  breakdown = [],
  breakdownNote,
  sectionScores = {},
  sectionSource = 'llm_judgment',
}) {
  const sections = Object.entries(sectionScores || {});
  return (
    <div className="space-y-5">
      {/* Overall */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl bg-slate-50 p-4">
        <div className="flex items-center gap-3">
          <span className="flex h-9 w-9 items-center justify-center rounded-lg bg-white text-accent-600 shadow-soft">
            <Sigma className="h-5 w-5" />
          </span>
          <div>
            <p className="text-xs font-medium uppercase tracking-wide text-slate-400">Overall job match</p>
            <p className="text-2xl font-bold text-slate-900">{fmt(overall)}<span className="text-sm font-normal text-slate-400">/100</span></p>
          </div>
        </div>
        <ProvenanceBadge source={overallSource} />
      </div>

      {/* Measured components */}
      {breakdown.length > 0 && (
        <div>
          <div className="mb-2 flex items-center gap-2">
            <h4 className="text-sm font-semibold text-slate-800">Measured components</h4>
            <ProvenanceBadge source="measured" />
          </div>
          <div className="overflow-hidden rounded-xl border border-slate-200">
            <table className="w-full text-sm">
              <thead className="bg-slate-50 text-left text-[11px] uppercase tracking-wide text-slate-400">
                <tr>
                  <th className="px-3 py-2 font-medium">Component</th>
                  <th className="px-3 py-2 font-medium">Value</th>
                  <th className="px-3 py-2 font-medium">Weight</th>
                  <th className="px-3 py-2 font-medium">Points</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {breakdown.map((b) => (
                  <tr key={b.component} title={b.method}>
                    <th className="px-3 py-2 text-left font-medium text-slate-700">{LABELS[b.component] || b.component}</th>
                    <td className="px-3 py-2 text-slate-600">{fmt(b.value)}</td>
                    <td className="px-3 py-2 text-slate-500">{b.weight != null ? `${Math.round(b.weight * 100)}%` : '—'}</td>
                    <td className="px-3 py-2 font-semibold text-slate-800">+{b.contribution != null ? b.contribution : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {breakdownNote && <p className="mt-1.5 text-xs text-slate-400">{breakdownNote}</p>}
        </div>
      )}

      {/* LLM section judgments */}
      {sections.length > 0 && (
        <div>
          <div className="mb-2 flex items-center gap-2">
            <Cpu className="h-4 w-4 text-slate-400" />
            <h4 className="text-sm font-semibold text-slate-800">Section judgments</h4>
            <ProvenanceBadge source={sectionSource} />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            {sections.map(([k, v]) => (
              <div key={k} className="rounded-xl border border-slate-200 p-3">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-600">{k.replace(/_/g, ' ')}</span>
                  <Badge tone={clamp(v) >= 70 ? 'emerald' : clamp(v) >= 50 ? 'amber' : 'rose'}>{fmt(v)}</Badge>
                </div>
                <Bar value={v} className={cn(sectionSource === 'demo_heuristic' && 'opacity-60')} />
              </div>
            ))}
          </div>
          {sectionSource !== 'measured' && (
            <p className="mt-1.5 text-xs text-slate-400">
              These are {sectionSource === 'demo_heuristic' ? 'heuristic demo' : 'LLM-generated'} judgments, not mathematically verified.
            </p>
          )}
        </div>
      )}
    </div>
  );
}