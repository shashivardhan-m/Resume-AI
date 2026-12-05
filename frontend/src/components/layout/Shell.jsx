import React, { useEffect, useState } from 'react';
import {
  History, LayoutDashboard, Menu, Plus, Settings as SettingsIcon, Sparkles, X,
} from 'lucide-react';
import { useApp } from '../../state/AppContext';
import { getHealth } from '../../lib/api';
import { Badge, Button, IconButton } from '../ui';
import { cn } from '../../lib/utils';

const NAV = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'analyze', label: 'New analysis', icon: Sparkles },
  { id: 'history', label: 'History', icon: History },
  { id: 'settings', label: 'Settings', icon: SettingsIcon },
];

const TITLES = {
  dashboard: 'Dashboard',
  analyze: 'New analysis',
  results: 'Analysis results',
  improvement: 'Resume improvement',
  history: 'History',
  settings: 'Settings',
  landing: '',
};

function Brand() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-accent-500 to-brand-500 shadow-glow">
        <Sparkles className="h-5 w-5 text-white" />
      </div>
      <div className="leading-tight">
        <div className="text-sm font-semibold text-white">ResumeAI</div>
        <div className="text-[10px] uppercase tracking-wider text-navy-300">Analyzer</div>
      </div>
    </div>
  );
}

function HealthBadge() {
  const [health, setHealth] = useState(null);
  useEffect(() => {
    let alive = true;
    getHealth().then((h) => alive && setHealth(h)).catch(() => alive && setHealth(null));
    return () => { alive = false; };
  }, []);
  if (!health) return null;
  const live = health.gemini_api_configured;
  return (
    <Badge tone={live ? 'emerald' : 'amber'} className="hidden sm:inline-flex">
      <span className={cn('h-1.5 w-1.5 rounded-full', live ? 'bg-emerald-500' : 'bg-amber-500')} />
      {live ? 'Gemini live' : 'Demo mode'}
    </Badge>
  );
}

export default function Shell({ children }) {
  const { route, navigate, user, logout } = useApp();
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => { setMobileOpen(false); }, [route]);

  const nav = (
    <nav className="flex flex-1 flex-col gap-1 px-3">
      {NAV.map((item) => {
        const active = route === item.id || (item.id === 'analyze' && (route === 'results' || route === 'improvement'));
        return (
          <button
            key={item.id}
            onClick={() => navigate(item.id)}
            className={cn(
              'flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors',
              active ? 'bg-navy-800 text-white' : 'text-navy-200 hover:bg-navy-900 hover:text-white',
            )}
          >
            <item.icon className="h-5 w-5" />
            {item.label}
          </button>
        );
      })}
    </nav>
  );

  return (
    <div className="min-h-screen bg-slate-50">
      {/* Desktop sidebar */}
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 flex-col bg-navy-950 p-4 lg:flex">
        <Brand />
        <div className="mt-6">
          <Button
            variant="primary"
            className="w-full"
            icon={Plus}
            onClick={() => navigate('analyze')}
          >
            New analysis
          </Button>
        </div>
        <div className="mt-6 flex-1">{nav}</div>
        <div className="rounded-xl bg-navy-900 p-3 text-xs text-navy-200">
          <p className="font-medium text-white">Heuristic, not an ATS</p>
          <p className="mt-1 leading-relaxed">Scores are job-suitability signals, not hiring decisions.</p>
        </div>
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div className="absolute inset-0 bg-navy-950/50 backdrop-blur-sm" onClick={() => setMobileOpen(false)} />
          <aside className="absolute inset-y-0 left-0 flex w-72 flex-col bg-navy-950 p-4 animate-slide-up">
            <div className="flex items-center justify-between">
              <Brand />
              <IconButton icon={X} label="Close menu" onClick={() => setMobileOpen(false)} className="text-navy-200 hover:bg-navy-900 hover:text-white" />
            </div>
            <div className="mt-6">
              <Button variant="primary" className="w-full" icon={Plus} onClick={() => navigate('analyze')}>New analysis</Button>
            </div>
            <div className="mt-6 flex-1">{nav}</div>
          </aside>
        </div>
      )}

      {/* Main column */}
      <div className="lg:pl-64">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-slate-200 bg-white/80 px-4 backdrop-blur sm:px-6">
          <IconButton icon={Menu} label="Open menu" className="lg:hidden" onClick={() => setMobileOpen(true)} />
          <h1 className="flex-1 truncate text-base font-semibold text-slate-900">{TITLES[route] || 'ResumeAI'}</h1>
          <HealthBadge />
          {user && (
            <button
              type="button"
              onClick={logout}
              title={user.email}
              className="hidden max-w-[10rem] truncate rounded-lg px-2.5 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 sm:inline-flex"
            >
              {user.email} · Sign out
            </button>
          )}
          <Button variant="secondary" size="sm" icon={Plus} className="hidden sm:inline-flex" onClick={() => navigate('analyze')}>
            New
          </Button>
        </header>
        <main className="mx-auto w-full max-w-6xl px-4 py-6 sm:px-6 lg:py-8">{children}</main>
      </div>
    </div>
  );
}