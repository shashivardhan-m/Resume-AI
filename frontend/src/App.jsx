import React from 'react';
import { AppProvider, useApp } from './state/AppContext';
import Shell from './components/layout/Shell';
import { Toaster } from './components/ui';
import Landing from './pages/Landing';
import Dashboard from './pages/Dashboard';
import Analyze from './pages/Analyze';
import Results from './pages/Results';
import Improvement from './pages/Improvement';
import History from './pages/History';
import Settings from './pages/Settings';
import Login from './pages/Login';

const PAGES = {
  dashboard: Dashboard,
  analyze: Analyze,
  results: Results,
  improvement: Improvement,
  history: History,
  settings: Settings,
};

function Root() {
  const { route, toasts, dismissToast, user, authRequired } = useApp();

  if (route === 'landing') {
    return (
      <>
        <Landing />
        <Toaster toasts={toasts} onDismiss={dismissToast} />
      </>
    );
  }

  // Gate protected pages behind authentication when the API requires it.
  if (authRequired && !user) {
    return (
      <>
        <Login />
        <Toaster toasts={toasts} onDismiss={dismissToast} />
      </>
    );
  }

  const Page = PAGES[route] || Dashboard;
  return (
    <>
      <Shell>
        <Page />
      </Shell>
      <Toaster toasts={toasts} onDismiss={dismissToast} />
    </>
  );
}

export default function App() {
  return (
    <AppProvider>
      <Root />
    </AppProvider>
  );
}