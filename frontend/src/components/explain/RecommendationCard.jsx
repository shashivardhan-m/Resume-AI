import React from 'react';
import { Eye, MapPin, HelpCircle, Wrench, Quote, Gauge, Zap } from 'lucide-react';
import { Badge } from '../ui';

function Block({ icon: Icon, label, children }) {
  return (
    <div className="rounded-lg bg-slate-50 p-2.5">
      <div className="flex items-center gap-1 text-[11px] font-medium uppercase tracking-wide text-slate-400">
        <Icon className="h-3 w-3" /> {label}
      </div>
      <div className="mt-0.5 text-sm text-slate-700">{children}</div>
    </div>
  );
}

export default function RecommendationCard({ bullet }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="text-sm font-semibold text-slate-900">Improve a bullet</h4>
        {bullet.section && <Badge tone="slate">{bullet.section}</Badge>}
      </div>

      <div className="mt-3 grid gap-2 sm:grid-cols-2">
        <Block icon={Eye} label="Detected">
          <span className="line-through decoration-rose-300">{bullet.original}</span>
        </Block>
        <Block icon={MapPin} label="Where">
          {bullet.evidence || bullet.section || 'Experience section'}
        </Block>
        <Block icon={HelpCircle} label="Why it is weak">{bullet.reason}</Block>
        <Block icon={Wrench} label="How to improve">
          <span className="text-emerald-700">{bullet.rewrite}</span>
        </Block>
      </div>

      {bullet.metric_to_measure && (
        <p className="mt-2.5 flex items-start gap-1.5 text-xs text-slate-600">
          <Gauge className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent-500" />
          Measure: {bullet.metric_to_measure}
        </p>
      )}
      {bullet.suggested_action_verbs?.length > 0 && (
        <p className="mt-1.5 flex flex-wrap items-center gap-1.5 text-xs text-slate-500">
          <Zap className="h-3.5 w-3.5 text-amber-500" />
          Try verbs:
          {bullet.suggested_action_verbs.map((v) => (
            <span key={v} className="rounded bg-slate-100 px-1.5 py-0.5 font-medium text-slate-600">{v}</span>
          ))}
        </p>
      )}
      <p className="mt-2 flex items-center gap-1 text-[11px] text-slate-400">
        <Quote className="h-3 w-3" /> Rewrites use placeholders — never invented numbers.
      </p>
    </div>
  );
}