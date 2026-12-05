import React from 'react';
import { AlertTriangle, Target, Flag, FlagOff } from 'lucide-react';
import { cn } from '../../lib/utils';

const KEY = (id) => `resume_ai_fp_${id ?? 'none'}`;

function loadIncorrect(id) {
  try {
    return new Set(JSON.parse(localStorage.getItem(KEY(id)) || '[]'));
  } catch {
    return new Set();
  }
}

export default function MissingSkillsPanel({ items = [], analysisId }) {
  const [incorrect, setIncorrect] = React.useState(() => loadIncorrect(analysisId));

  React.useEffect(() => {
    setIncorrect(loadIncorrect(analysisId));
  }, [analysisId]);

  const toggle = (skill) => {
    setIncorrect((prev) => {
      const next = new Set(prev);
      next.has(skill) ? next.delete(skill) : next.add(skill);
      try { localStorage.setItem(KEY(analysisId), JSON.stringify([...next])); } catch { /* ignore */ }
      return next;
    });
  };

  if (!items.length) return null;

  return (
    <div className="grid gap-3">
      {items.map((m) => {
        const flagged = incorrect.has(m.skill);
        return (
          <div
            key={m.skill}
            className={cn(
              'rounded-xl border p-4 transition-colors',
              flagged ? 'border-slate-200 bg-slate-50 opacity-70' : 'border-amber-200 bg-amber-50/40',
            )}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <AlertTriangle className={cn('h-4 w-4', flagged ? 'text-slate-400' : 'text-amber-500')} />
                <span className={cn('text-sm font-semibold', flagged ? 'text-slate-500 line-through' : 'text-slate-900')}>
                  {m.skill}
                </span>
                {m.can_be_false_positive && !flagged && (
                  <span className="rounded-full bg-white px-2 py-0.5 text-[10px] font-medium text-amber-700 ring-1 ring-amber-200">
                    may be a false positive
                  </span>
                )}
              </div>
              <button
                type="button"
                onClick={() => toggle(m.skill)}
                className={cn(
                  'inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition-colors',
                  flagged
                    ? 'bg-slate-200 text-slate-600 hover:bg-slate-300'
                    : 'bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-50',
                )}
              >
                {flagged ? <FlagOff className="h-3.5 w-3.5" /> : <Flag className="h-3.5 w-3.5" />}
                {flagged ? 'Marked incorrect' : 'Mark as incorrect'}
              </button>
            </div>
            <div className="mt-2 space-y-1.5 text-sm">
              <p className="flex items-start gap-1.5 text-slate-600">
                <Target className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
                {m.jd_requirement || '—'}
              </p>
              <p className="text-xs text-slate-500">{m.why_missing}</p>
            </div>
          </div>
        );
      })}
    </div>
  );
}