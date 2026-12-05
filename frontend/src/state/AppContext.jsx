import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import {
  analyzeResume, hybridMatch, login as apiLogin, register as apiRegister,
  logout as apiLogout, getMe, getHealth, getToken,
} from '../lib/api';

const AppContext = createContext(null);

const ROUTES = ['landing', 'login', 'dashboard', 'analyze', 'results', 'improvement', 'history', 'settings'];

function readRoute() {
  const raw = (window.location.hash || '').replace(/^#\/?/, '').trim();
  return ROUTES.includes(raw) ? raw : 'landing';
}

const DEFAULT_SETTINGS = {
  showDemoBanner: true,
  autoOpenResults: true,
  storeRawText: false,
};

function loadSettings() {
  try {
    const raw = localStorage.getItem('resume_ai_settings');
    return raw ? { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } : DEFAULT_SETTINGS;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function AppProvider({ children }) {
  const [route, setRoute] = useState(readRoute);
  const [result, setResult] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState(null);
  const [toasts, setToasts] = useState([]);
  const [settings, setSettings] = useState(loadSettings);
  const [user, setUser] = useState(null);
  const [authRequired, setAuthRequired] = useState(false);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const h = await getHealth();
        if (active) setAuthRequired(Boolean(h.auth_required));
      } catch {
        /* offline: leave defaults */
      }
      if (getToken()) {
        try {
          const me = await getMe();
          if (active) setUser(me);
        } catch {
          apiLogout();
        }
      }
    })();
    return () => { active = false; };
  }, []);

  const login = useCallback(async (email, password) => {
    await apiLogin(email, password);
    const me = await getMe();
    setUser(me);
    navigate('dashboard');
    pushToast('Signed in.', 'success');
  }, [navigate, pushToast]);

  const register = useCallback(async (email, password) => {
    await apiRegister(email, password);
    const me = await getMe();
    setUser(me);
    navigate('dashboard');
    pushToast('Account created.', 'success');
  }, [navigate, pushToast]);

  const logout = useCallback(() => {
    apiLogout();
    setUser(null);
    navigate('landing');
  }, [navigate]);

  useEffect(() => {
    const onHash = () => setRoute(readRoute());
    window.addEventListener('hashchange', onHash);
    if (!window.location.hash) window.location.hash = '#/landing';
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem('resume_ai_settings', JSON.stringify(settings));
    } catch {
      /* ignore quota errors */
    }
  }, [settings]);

  const navigate = useCallback((next) => {
    if (!ROUTES.includes(next)) return;
    window.location.hash = `#/${next}`;
    setRoute(next);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const pushToast = useCallback((message, tone = 'default') => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev, { id, message, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4000);
  }, []);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const updateSettings = useCallback((patch) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const runAnalysis = useCallback(
    async ({ file, resumeText, jobDescription, jobTitle }) => {
      setAnalyzing(true);
      setError(null);
      try {
        const analysis = await analyzeResume({ file, resumeText, jobDescription, jobTitle });
        let merged = { ...analysis };
        if (jobDescription && jobDescription.trim()) {
          try {
            const hybrid = await hybridMatch({ file, resumeText, jobDescription });
            merged = {
              ...merged,
              semantic_match: hybrid.semantic_match,
              keyword_match: hybrid.keyword_match,
              exact_skill_match: hybrid.exact_skill_match,
              experience_match: hybrid.experience_match,
              hybrid_requirements: hybrid.requirements,
              semantic_available: hybrid.semantic_available,
              semantic_model: hybrid.semantic_model,
              skill_matches: hybrid.skill_matches,
              semantic_matches: hybrid.semantic_matches,
              missing_skills_detail: hybrid.missing_skills_detail,
              hybrid_score_breakdown: hybrid.score_breakdown,
              hybrid_score_provenance: hybrid.score_provenance,
            };
          } catch {
            /* hybrid/semantic is optional; keep base analysis */
          }
        }
        setResult(merged);
        if (settings.autoOpenResults) navigate('results');
        pushToast(analysis.demo_mode ? 'Analysis complete (demo mode).' : 'Analysis complete.', 'success');
        return merged;
      } catch (e) {
        setError(e.message || 'Analysis failed.');
        pushToast(e.message || 'Analysis failed.', 'error');
        return null;
      } finally {
        setAnalyzing(false);
      }
    },
    [navigate, pushToast, settings.autoOpenResults],
  );

  const value = useMemo(
    () => ({
      route, navigate, result, setResult, analyzing, error, setError,
      toasts, pushToast, dismissToast, settings, updateSettings, runAnalysis,
      user, authRequired, login, register, logout,
    }),
    [route, navigate, result, analyzing, error, toasts, pushToast, dismissToast, settings, updateSettings, runAnalysis,
      user, authRequired, login, register, logout],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useApp() {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used within AppProvider');
  return ctx;
}