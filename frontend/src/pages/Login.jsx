import React, { useState } from 'react';
import { Lock, Mail, Sparkles } from 'lucide-react';
import { useApp } from '../state/AppContext';
import { Button, Card, Field, Input } from '../components/ui';

export default function Login() {
  const { login, register, navigate } = useApp();
  const [mode, setMode] = useState('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (mode === 'login') await login(email, password);
      else await register(email, password);
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-50 p-4">
      <Card className="w-full max-w-md p-8">
        <div className="mb-6 flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent-50">
            <Lock className="h-5 w-5 text-accent-600" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-slate-900">
              {mode === 'login' ? 'Sign in' : 'Create account'}
            </h1>
            <p className="text-xs text-slate-400">Your analyses are private to your account.</p>
          </div>
        </div>

        <form onSubmit={submit} className="space-y-4">
          <Field label="Email" htmlFor="email">
            <Input id="email" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" />
          </Field>
          <Field label="Password" htmlFor="password" error={error} hint={mode === 'register' ? 'At least 8 characters.' : undefined}>
            <Input id="password" type="password" required minLength={mode === 'register' ? 8 : 1} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="••••••••" />
          </Field>
          <Button type="submit" loading={busy} icon={Sparkles} className="w-full">
            {mode === 'login' ? 'Sign in' : 'Create account'}
          </Button>
        </form>

        <div className="mt-5 flex items-center justify-between text-sm">
          <button
            type="button"
            className="font-medium text-accent-600 hover:text-accent-700"
            onClick={() => { setMode(mode === 'login' ? 'register' : 'login'); setError(null); }}
          >
            {mode === 'login' ? 'Need an account?' : 'Have an account?'}
          </button>
          <button type="button" className="text-slate-500 hover:text-slate-700" onClick={() => navigate('landing')}>
            Back
          </button>
        </div>
      </Card>
    </div>
  );
}