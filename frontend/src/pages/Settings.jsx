import React, { useEffect, useState } from 'react';
import { Activity, Cpu, KeyRound, ShieldCheck, SlidersHorizontal } from 'lucide-react';
import { useApp } from '../state/AppContext';
import { getHealth, getUsage } from '../lib/api';
import {
  Badge, Card, CardContent, CardHeader, CardTitle, Skeleton, Stat, Toggle,
} from '../components/ui';

export default function Settings() {
  const { settings, updateSettings } = useApp();
  const [health, setHealth] = useState(null);
  const [usage, setUsage] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let alive = true;
    Promise.all([getHealth(), getUsage()])
      .then(([h, u]) => { if (alive) { setHealth(h); setUsage(u.usage || u); } })
      .catch((e) => alive && setError(e.message))
      .finally(() => alive && setLoading(false));
    return () => { alive = false; };
  }, []);

  const live = health?.gemini_api_configured;

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">Settings</h2>
        <p className="mt-1 text-sm text-slate-500">API configuration, privacy, and analysis preferences.</p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-700">
          Could not reach the backend: {error}
        </div>
      )}

      {/* API configuration */}
      <Card>
        <CardHeader><CardTitle className="flex items-center gap-2"><KeyRound className="h-4 w-4 text-accent-600" /> API configuration</CardTitle></CardHeader>
        <CardContent className="space-y-4">
          {loading ? (
            <div className="space-y-2"><Skeleton className="h-4 w-40" /><Skeleton className="h-4 w-56" /></div>
          ) : (
            <>
              <div className="flex items-center justify-between">
                <span className="text-sm text-slate-600">Gemini API</span>
                <Badge tone={live ? 'emerald' : 'amber'}>
                  <span className={`h-1.5 w-1.5 rounded-full ${live ? 'bg-emerald-500' : 'bg-amber-500'}`} />
                  {live ? 'Configured' : 'Not configured (demo mode)'}
                </Badge>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm text-slate-600">Model</span>
                <span className="text-sm font-medium text-slate-800">{health?.model || '—'}</span>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-sm text-slate-600">Demo mode allowed</span>
                <Badge tone={health?.demo_mode_allowed ? 'accent' : 'slate'}>{health?.demo_mode_allowed ? 'Yes' : 'No'}</Badge>
              </div>
            </>
          )}
          <p className="text-xs text-slate-400">
            Set <code>GEMINI_API_KEY</code> in the backend <code>.env</code> to enable live AI analysis. Without it, the app runs in clearly-labelled demo mode.
          </p>
        </CardContent>
      </Card>

      {/* Usage */}
      <Card>
        <CardHeader><CardTitle className="flex items-center gap-2"><Activity className="h-4 w-4 text-accent-600" /> Token & API usage</CardTitle></CardHeader>
        <CardContent>
          {loading ? (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4"><Skeleton className="h-16" /><Skeleton className="h-16" /><Skeleton className="h-16" /><Skeleton className="h-16" /></div>
          ) : (
            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
              <Stat label="API calls" value={usage?.api_calls ?? 0} icon={Cpu} />
              <Stat label="Prompt tokens" value={usage?.prompt_tokens ?? 0} />
              <Stat label="Output tokens" value={usage?.candidates_tokens ?? 0} />
              <Stat label="Total tokens" value={usage?.total_tokens ?? 0} />
            </div>
          )}
          <p className="mt-3 text-xs text-slate-400">Counters are per backend process and reset when the server restarts.</p>
        </CardContent>
      </Card>

      {/* Privacy */}
      <Card>
        <CardHeader><CardTitle className="flex items-center gap-2"><ShieldCheck className="h-4 w-4 text-accent-600" /> Privacy</CardTitle></CardHeader>
        <CardContent className="divide-y divide-slate-100">
          <Toggle
            id="storeRawText"
            checked={settings.storeRawText}
            onChange={(v) => updateSettings({ storeRawText: v })}
            label="Keep raw resume text in this browser session"
            description="Preference only. The backend stores a truncated copy for history; this toggle controls local retention."
          />
          <Toggle
            id="showDemoBanner"
            checked={settings.showDemoBanner}
            onChange={(v) => updateSettings({ showDemoBanner: v })}
            label="Show demo-mode banner"
            description="Display a clear notice when results come from the heuristic demo path."
          />
        </CardContent>
      </Card>

      {/* Preferences */}
      <Card>
        <CardHeader><CardTitle className="flex items-center gap-2"><SlidersHorizontal className="h-4 w-4 text-accent-600" /> Analysis preferences</CardTitle></CardHeader>
        <CardContent className="divide-y divide-slate-100">
          <Toggle
            id="autoOpenResults"
            checked={settings.autoOpenResults}
            onChange={(v) => updateSettings({ autoOpenResults: v })}
            label="Open results automatically after analysis"
            description="When off, you stay on the upload screen after analysis completes."
          />
        </CardContent>
      </Card>
    </div>
  );
}