import React from 'react';
import { Info } from 'lucide-react';
import { cn } from '../../lib/utils';

const TYPE = {
  exact: { label: 'Exact', tone: 'bg-emerald-50 text-emerald-700' },
  semantic: { label: 'Semantic', tone: 'bg-brand-50 text-brand-700' },
};

export default function ConfidenceBadge({ matchType = 'exact', confidence, meaning, className }) {
  const t = TYPE[matchType] || TYPE.exact;
  const pct = confidence == null ? null : Math.round(confidence * 100);
  return (
    <span className={cn('inline-flex flex-col gap-1', className)}>
      <span className="inline-flex items-center gap-1.5">
        <span className={cn('inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium', t.tone)}>
          {t.label}
        </span>
        <span className="text-xs font-semibold text-slate-700">
          {pct == null ? '—' : `${pct}%`}
        </span>
        {meaning && (
          <details className="relative inline-block">
            <summary className="inline-flex cursor-pointer list-none text-slate-400 hover:text-slate-600" aria-label="How confidence is computed">
              <Info className="h-3.5 w-3.5" />
            </summary>
            <span className="absolute left-0 z-10 mt-1 w-64 rounded-lg border border-slate-200 bg-white p-2.5 text-xs font-normal text-slate-600 shadow-lift">
              {meaning}
            </span>
          </details>
        )}
      </span>
    </span>
  );
}