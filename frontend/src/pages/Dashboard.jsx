import React, { useEffect, useState } from 'react';
import { Activity, ArrowRight, FileText, Plus, Sparkles, Target, TrendingUp } from 'lucide-react';
import { useApp } from '../state/AppContext';
import { getHistory } from '../lib/api';
import {
  Badge, Button, Card, CardContent, CardHeader, CardTitle, EmptyState, ErrorState,
  SectionHeading, Skeleton, Stat,
} from '../components/ui';
import { formatDate } from '../lib/utils';

export default function Dashboard() {
  const { navigate } = useApp();
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    getHistory()
      .then((data) => alive && setItems(data))
      .catch((e) => alive && setError(e.message))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, []);

  const total = items.length;
  const avg = total ? Math.round(items.reduce((s, i) => s + (i.score || 0), 0) / total) : null;
  const recent = items.slice(0, 5);

  const openItem = (id) => {
    navigate('history');
  };

  return (
    <div className="space-y-6">
      {/* Welcome */}
      <Card className="overflow-hidden border-0 bg-navy-950 text-white">
        <div className="relative p-6 sm:p-8">
          <div className="pointer-events-none absolute -right-10 -top-10 h-48 w-48 rounded-full bg-accent-600/30 blur-3xl" />
          <div className="relative">
            <Badge tone="accent" className="bg-white/10 text-accent-100"><Sparkles className="h-3.5 w-3.5" /> Workspace</Badge>
            <h2 className="mt-3 text-2xl font-bold sm:text-3xl">Welcome back</h2>
            <p className="mt-2 max-w-xl text-sm text-navy-200">
              Upload a resume, add the target role, and get an explainable match breakdown in seconds.
            </p>
            <div className="mt-5 flex flex-wrap gap-3">
              <Button icon={Plus} onClick={() => navigate('analyze')}>New analysis</Button>
              <Button variant="secondary" icon={ArrowRight} onClick={() => navigate('history')}>View history</Button>
            </div>
          </div>
        </div>
      </Card>

      {/* Stats */}
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Total analyses" value={loading ? '—' : total} icon={FileText} />
        <Stat label="Average match" value={loading ? '—' : avg} suffix={avg == null ? '' : '/100'} icon={TrendingUp} />
        <Stat label="Recent activity" value={loading ? '—' : Math.min(total, 5)} suffix="shown" icon={Activity} />
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Recent analyses */}
        <div className="lg:col-span-2">
          <SectionHeading
            title="Recent analyses"
            description="Your latest resume evaluations"
            action={<Button variant="ghost" size="sm" icon={ArrowRight} onClick={() => navigate('history')}>View all</Button>}
          />
          {loading ? (
            <div className="space-y-3">
              {[0, 1, 2].map((i) => <Card key={i} className="p-4"><Skeleton className="h-4 w-40" /><Skeleton className="mt-3 h-3 w-full" /></Card>)}
            </div>
          ) : error ? (
            <ErrorState description={error} onRetry={() => window.location.reload()} />
          ) : recent.length === 0 ? (
            <EmptyState
              icon={FileText}
              title="No analyses yet"
              description="Run your first analysis to see it here."
              action={<Button size="sm" icon={Plus} onClick={() => navigate('analyze')}>New analysis</Button>}
            />
          ) : (
            <div className="space-y-3">
              {recent.map((it) => (
                <Card key={it.id} className="flex items-center gap-4 p-4 transition-shadow hover:shadow-lift">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-50">
                    <FileText className="h-5 w-5 text-accent-600" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <p className="truncate text-sm font-medium text-slate-800">{it.file_name}</p>
                      {it.job_title && <Badge tone="slate" className="hidden sm:inline-flex">{it.job_title}</Badge>}
                    </div>
                    <p className="text-xs text-slate-400">{formatDate(it.created_at)}</p>
                  </div>
                  <div className="text-right">
                    <div className="text-lg font-bold text-slate-900">{it.score ?? '—'}</div>
                    <div className="text-[10px] uppercase text-slate-400">match</div>
                  </div>
                  <Button variant="secondary" size="sm" onClick={() => openItem(it.id)}>View</Button>
                </Card>
              ))}
            </div>
          )}
        </div>

        {/* Quick upload + activity */}
        <div className="space-y-6">
          <Card>
            <CardHeader><CardTitle>Quick upload</CardTitle></CardHeader>
            <CardContent>
              <button
                onClick={() => navigate('analyze')}
                className="flex w-full flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed border-slate-300 bg-slate-50/60 px-4 py-8 text-center transition-colors hover:border-accent-400 hover:bg-accent-50/40"
              >
                <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-white shadow-soft">
                  <Plus className="h-5 w-5 text-accent-600" />
                </div>
                <span className="text-sm font-medium text-slate-700">Upload a resume</span>
                <span className="text-xs text-slate-400">PDF, DOCX or TXT · up to 10 MB</span>
              </button>
            </CardContent>
          </Card>

          <Card>
            <CardHeader><CardTitle>Recent activity</CardTitle></CardHeader>
            <CardContent className="space-y-3">
              {loading ? (
                <><Skeleton className="h-3 w-full" /><Skeleton className="h-3 w-5/6" /><Skeleton className="h-3 w-4/6" /></>
              ) : recent.length === 0 ? (
                <p className="text-sm text-slate-400">No activity yet.</p>
              ) : (
                recent.slice(0, 4).map((it) => (
                  <div key={it.id} className="flex items-start gap-2.5">
                    <Target className="mt-0.5 h-4 w-4 text-accent-500" />
                    <div className="text-xs text-slate-600">
                      <span className="font-medium text-slate-800">{it.file_name}</span> scored {it.score ?? '—'}/100
                      <div className="text-slate-400">{formatDate(it.created_at)}</div>
                    </div>
                  </div>
                ))
              )}
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}