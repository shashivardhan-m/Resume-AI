import React from 'react';
import { AlertTriangle, Check, Inbox, Loader2, X } from 'lucide-react';
import { cn, clamp, scoreTone } from '../../lib/utils';

/* ----------------------------- Button ----------------------------- */
const BUTTON_VARIANTS = {
  primary: 'bg-accent-600 text-white hover:bg-accent-700 shadow-soft',
  secondary: 'bg-white text-slate-700 border border-slate-200 hover:bg-slate-50',
  ghost: 'text-slate-600 hover:bg-slate-100',
  danger: 'bg-rose-600 text-white hover:bg-rose-700',
  dark: 'bg-navy-900 text-white hover:bg-navy-800',
};
const BUTTON_SIZES = {
  sm: 'h-8 px-3 text-xs',
  md: 'h-10 px-4 text-sm',
  lg: 'h-12 px-6 text-base',
};

export function Button({
  variant = 'primary', size = 'md', loading = false, icon: Icon, className, children, disabled, ...rest
}) {
  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 rounded-xl font-medium transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed',
        BUTTON_VARIANTS[variant], BUTTON_SIZES[size], className,
      )}
      disabled={disabled || loading}
      {...rest}
    >
      {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : Icon ? <Icon className="h-4 w-4" /> : null}
      {children}
    </button>
  );
}

export function IconButton({ icon: Icon, className, label, ...rest }) {
  return (
    <button
      aria-label={label}
      className={cn('inline-flex h-9 w-9 items-center justify-center rounded-lg text-slate-500 transition-colors hover:bg-slate-100 hover:text-slate-700', className)}
      {...rest}
    >
      <Icon className="h-5 w-5" />
    </button>
  );
}

/* ----------------------------- Card ----------------------------- */
export function Card({ className, children, ...rest }) {
  return <div className={cn('card', className)} {...rest}>{children}</div>;
}
export function CardHeader({ className, children }) {
  return <div className={cn('flex items-start justify-between gap-3 p-5 pb-0', className)}>{children}</div>;
}
export function CardTitle({ className, children }) {
  return <h3 className={cn('text-base font-semibold text-slate-900', className)}>{children}</h3>;
}
export function CardContent({ className, children }) {
  return <div className={cn('p-5', className)}>{children}</div>;
}

/* ----------------------------- Badges / chips ----------------------------- */
const TONES = {
  slate: 'bg-slate-100 text-slate-700',
  accent: 'bg-accent-50 text-accent-700',
  emerald: 'bg-emerald-50 text-emerald-700',
  amber: 'bg-amber-50 text-amber-700',
  rose: 'bg-rose-50 text-rose-700',
  blue: 'bg-brand-50 text-brand-700',
};
export function Badge({ tone = 'slate', className, children }) {
  return (
    <span className={cn('inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium', TONES[tone] || TONES.slate, className)}>
      {children}
    </span>
  );
}
export function Chip({ tone = 'slate', children }) {
  return (
    <span className={cn('inline-flex items-center rounded-lg px-2.5 py-1 text-xs font-medium', TONES[tone] || TONES.slate)}>
      {children}
    </span>
  );
}

/* ----------------------------- Form controls ----------------------------- */
export function Label({ htmlFor, children, className }) {
  return (
    <label htmlFor={htmlFor} className={cn('mb-1.5 block text-sm font-medium text-slate-700', className)}>
      {children}
    </label>
  );
}

const FIELD_BASE =
  'w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 transition-shadow focus:border-accent-400 focus:outline-none focus:ring-4 focus:ring-accent-500/10 disabled:bg-slate-50';

export function Input({ className, invalid, ...rest }) {
  return <input className={cn(FIELD_BASE, invalid && 'border-rose-300 focus:border-rose-400 focus:ring-rose-500/10', className)} {...rest} />;
}

export function Textarea({ className, invalid, ...rest }) {
  return <textarea className={cn(FIELD_BASE, 'min-h-[120px] resize-y', invalid && 'border-rose-300', className)} {...rest} />;
}

export function Field({ label, htmlFor, error, hint, children, className }) {
  return (
    <div className={className}>
      {label && <Label htmlFor={htmlFor}>{label}</Label>}
      {children}
      {error ? (
        <p className="mt-1.5 flex items-center gap-1 text-xs text-rose-600">
          <AlertTriangle className="h-3.5 w-3.5" /> {error}
        </p>
      ) : hint ? (
        <p className="mt-1.5 text-xs text-slate-500">{hint}</p>
      ) : null}
    </div>
  );
}

export function Toggle({ checked, onChange, label, description, id }) {
  return (
    <div className="flex items-center justify-between gap-4 py-3">
      <div>
        <div id={id} className="text-sm font-medium text-slate-800">{label}</div>
        {description && <div className="text-xs text-slate-500">{description}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-labelledby={id}
        onClick={() => onChange(!checked)}
        className={cn('relative h-6 w-11 shrink-0 rounded-full transition-colors', checked ? 'bg-accent-600' : 'bg-slate-300')}
      >
        <span className={cn('absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-transform', checked ? 'translate-x-5' : 'translate-x-0.5')} />
      </button>
    </div>
  );
}

/* ----------------------------- Feedback states ----------------------------- */
export function Spinner({ className }) {
  return <Loader2 className={cn('h-5 w-5 animate-spin text-accent-600', className)} />;
}

export function Skeleton({ className }) {
  return <div className={cn('shimmer rounded-lg', className)} />;
}

export function SkeletonCard() {
  return (
    <Card className="p-5">
      <Skeleton className="h-4 w-24" />
      <Skeleton className="mt-3 h-8 w-32" />
      <Skeleton className="mt-4 h-3 w-full" />
      <Skeleton className="mt-2 h-3 w-4/5" />
    </Card>
  );
}

export function EmptyState({ icon: Icon = Inbox, title, description, action }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-300 bg-slate-50/60 px-6 py-12 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-white shadow-soft">
        <Icon className="h-6 w-6 text-slate-400" />
      </div>
      <p className="text-sm font-semibold text-slate-800">{title}</p>
      {description && <p className="mt-1 max-w-sm text-sm text-slate-500">{description}</p>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ErrorState({ title = 'Something went wrong', description, onRetry }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-rose-200 bg-rose-50/70 px-6 py-10 text-center">
      <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-white shadow-soft">
        <AlertTriangle className="h-6 w-6 text-rose-500" />
      </div>
      <p className="text-sm font-semibold text-rose-800">{title}</p>
      {description && <p className="mt-1 max-w-md text-sm text-rose-600">{description}</p>}
      {onRetry && (
        <Button variant="secondary" size="sm" className="mt-4" onClick={onRetry}>
          Try again
        </Button>
      )}
    </div>
  );
}

/* ----------------------------- Data viz (real data only) ----------------------------- */
export function ScoreRing({ value, size = 132, stroke = 12, label, tone }) {
  const v = value == null ? 0 : clamp(value);
  const t = tone || scoreTone(value);
  const colors = {
    emerald: '#10b981', accent: '#6366f1', amber: '#f59e0b', rose: '#f43f5e', slate: '#94a3b8',
  };
  const radius = (size - stroke) / 2;
  const circ = 2 * Math.PI * radius;
  const offset = circ - (v / 100) * circ;
  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle cx={size / 2} cy={size / 2} r={radius} stroke="#e2e8f0" strokeWidth={stroke} fill="none" />
        <circle
          cx={size / 2} cy={size / 2} r={radius}
          stroke={colors[t] || colors.accent} strokeWidth={stroke} fill="none"
          strokeLinecap="round" strokeDasharray={circ} strokeDashoffset={offset}
          style={{ transition: 'stroke-dashoffset 700ms cubic-bezier(0.16,1,0.3,1)' }}
        />
      </svg>
      <div className="absolute flex flex-col items-center">
        <span className="text-2xl font-bold text-slate-900">{value == null ? '—' : Math.round(v)}</span>
        {label && <span className="text-[10px] font-medium uppercase tracking-wide text-slate-400">{label}</span>}
      </div>
    </div>
  );
}

export function Bar({ value, tone, className }) {
  const v = value == null ? 0 : clamp(value);
  const t = tone || scoreTone(value);
  const colors = {
    emerald: 'bg-emerald-500', accent: 'bg-accent-500', amber: 'bg-amber-500', rose: 'bg-rose-500', slate: 'bg-slate-400',
  };
  return (
    <div className={cn('h-2 w-full overflow-hidden rounded-full bg-slate-100', className)}>
      <div className={cn('h-full rounded-full transition-all duration-700', colors[t] || colors.accent)} style={{ width: `${v}%` }} />
    </div>
  );
}

export function Stat({ label, value, suffix, tone = 'slate', icon: Icon }) {
  return (
    <Card className="p-5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wide text-slate-400">{label}</span>
        {Icon && <Icon className="h-4 w-4 text-slate-300" />}
      </div>
      <div className="mt-2 flex items-baseline gap-1">
        <span className="text-2xl font-bold text-slate-900">{value == null ? '—' : value}</span>
        {suffix && <span className="text-sm text-slate-400">{suffix}</span>}
      </div>
    </Card>
  );
}

/* ----------------------------- Tabs ----------------------------- */
export function Tabs({ tabs, active, onChange }) {
  return (
    <div className="flex gap-1 rounded-xl bg-slate-100 p-1" role="tablist">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          role="tab"
          aria-selected={active === tab.id}
          onClick={() => onChange(tab.id)}
          className={cn(
            'flex-1 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors',
            active === tab.id ? 'bg-white text-slate-900 shadow-soft' : 'text-slate-500 hover:text-slate-700',
          )}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

/* ----------------------------- Modal ----------------------------- */
export function Modal({ open, onClose, title, children, footer }) {
  React.useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === 'Escape' && onClose();
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div className="absolute inset-0 bg-navy-950/40 backdrop-blur-sm animate-fade-in" onClick={onClose} />
      <div className="relative z-10 w-full max-w-lg rounded-2xl bg-white shadow-lift animate-slide-up">
        <div className="flex items-center justify-between border-b border-slate-100 p-5">
          <h3 className="text-base font-semibold text-slate-900">{title}</h3>
          <IconButton icon={X} label="Close" onClick={onClose} />
        </div>
        <div className="p-5">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-slate-100 p-4">{footer}</div>}
      </div>
    </div>
  );
}

/* ----------------------------- Toaster ----------------------------- */
export function Toaster({ toasts, onDismiss }) {
  return (
    <div className="pointer-events-none fixed bottom-4 right-4 z-[60] flex w-full max-w-sm flex-col gap-2">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={cn(
            'pointer-events-auto flex items-center gap-3 rounded-xl border bg-white p-3 shadow-lift animate-slide-up',
            t.tone === 'error' ? 'border-rose-200' : t.tone === 'success' ? 'border-emerald-200' : 'border-slate-200',
          )}
        >
          <span
            className={cn(
              'flex h-6 w-6 items-center justify-center rounded-full text-white',
              t.tone === 'error' ? 'bg-rose-500' : t.tone === 'success' ? 'bg-emerald-500' : 'bg-slate-400',
            )}
          >
            {t.tone === 'success' ? <Check className="h-4 w-4" /> : t.tone === 'error' ? <X className="h-4 w-4" /> : null}
          </span>
          <p className="flex-1 text-sm text-slate-700">{t.message}</p>
          <IconButton icon={X} label="Dismiss" onClick={() => onDismiss(t.id)} className="h-7 w-7" />
        </div>
      ))}
    </div>
  );
}

export function SectionHeading({ title, description, action }) {
  return (
    <div className="mb-4 flex items-end justify-between gap-3">
      <div>
        <h2 className="text-lg font-semibold text-slate-900">{title}</h2>
        {description && <p className="mt-0.5 text-sm text-slate-500">{description}</p>}
      </div>
      {action}
    </div>
  );
}