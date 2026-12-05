import React, { useEffect, useState } from 'react';
import {
  ArrowRight, Brain, CheckCircle2, FileText, Gauge, ShieldCheck, Sparkles, Target, Upload, Wand2,
} from 'lucide-react';
import { useApp } from '../state/AppContext';
import { getSample } from '../lib/api';
import { Badge, Button, Card, Spinner } from '../components/ui';

const FEATURES = [
  { icon: Gauge, title: 'Explainable job match', text: 'Overall match, ATS keyword overlap, and section-by-section signals — each with a clear method.' },
  { icon: Brain, title: 'Semantic similarity', text: 'Section-level Sentence Transformers compare your experience to each requirement, not just keywords.' },
  { icon: Target, title: 'Skill gap analysis', text: 'Alias-aware extraction preserves C++, C#, .NET, Node.js and CI/CD, then finds matched and missing skills.' },
  { icon: Wand2, title: 'Bullet rewrites', text: 'Weak bullets become STAR-style suggestions with stronger verbs and [insert verified metric] placeholders.' },
  { icon: ShieldCheck, title: 'No fabrication', text: 'The model is forbidden from inventing metrics, employers, or qualifications. Evidence is required.' },
  { icon: FileText, title: 'PDF, DOCX, TXT', text: 'Upload a resume in the format you already use. Parsing and validation are handled for you.' },
];

const STEPS = [
  { n: '01', title: 'Upload your resume', text: 'Drop a PDF, DOCX or TXT file. We extract and validate the text.' },
  { n: '02', title: 'Add the job', text: 'Paste the job description and title so matching is tailored to the role.' },
  { n: '03', title: 'Get the breakdown', text: 'Review scores, skill gaps, and evidence-backed rewrites you can accept or reject.' },
];

export default function Landing() {
  const { navigate, runAnalysis, analyzing } = useApp();
  const [sample, setSample] = useState(null);
  const [sampleError, setSampleError] = useState(false);

  useEffect(() => {
    let alive = true;
    getSample().then((s) => alive && setSample(s)).catch(() => alive && setSampleError(true));
    return () => { alive = false; };
  }, []);

  const runExample = () => {
    if (!sample) return;
    runAnalysis({
      resumeText: sample.resume_text,
      jobDescription: sample.job_description,
      jobTitle: sample.job_title,
    });
  };

  return (
    <div className="min-h-screen bg-white">
      {/* Nav */}
      <div className="absolute inset-x-0 top-0 z-10">
        <nav className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-accent-500 to-brand-500 shadow-glow">
              <Sparkles className="h-5 w-5 text-white" />
            </div>
            <span className="text-sm font-semibold text-white">ResumeAI</span>
          </div>
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" className="text-navy-100 hover:bg-white/10" onClick={() => navigate('dashboard')}>
              Dashboard
            </Button>
            <Button variant="primary" size="sm" icon={ArrowRight} onClick={() => navigate('analyze')}>
              Open app
            </Button>
          </div>
        </nav>
      </div>

      {/* Hero */}
      <section className="relative overflow-hidden bg-navy-950 pb-20 pt-28 sm:pt-32">
        <div className="pointer-events-none absolute -top-24 left-1/2 h-72 w-[42rem] -translate-x-1/2 rounded-full bg-accent-600/30 blur-3xl" />
        <div className="pointer-events-none absolute bottom-0 right-0 h-64 w-64 rounded-full bg-brand-500/20 blur-3xl" />
        <div className="relative mx-auto max-w-6xl px-4 text-center sm:px-6">
          <Badge tone="accent" className="bg-white/10 text-accent-100">
            <Sparkles className="h-3.5 w-3.5" /> AI-assisted resume analysis
          </Badge>
          <h1 className="mx-auto mt-5 max-w-3xl text-4xl font-bold leading-tight tracking-tight text-white sm:text-6xl">
            Know how your resume
            <span className="bg-gradient-to-r from-accent-300 to-brand-300 bg-clip-text text-transparent"> matches the job</span>
          </h1>
          <p className="mx-auto mt-5 max-w-2xl text-base text-navy-200 sm:text-lg">
            A hybrid analyzer that combines TF-IDF keyword matching, technical skill extraction, and
            section-level semantic similarity — with evidence for every recommendation.
          </p>
          <div className="mt-8 flex flex-col items-center justify-center gap-3 sm:flex-row">
            <Button size="lg" icon={Upload} onClick={() => navigate('analyze')}>Upload resume</Button>
            <Button size="lg" variant="secondary" icon={analyzing ? undefined : ArrowRight} loading={analyzing} onClick={runExample} disabled={!sample}>
              {analyzing ? 'Running example…' : 'See an example analysis'}
            </Button>
          </div>
          <p className="mt-4 text-xs text-navy-300">
            Heuristic job-suitability signals — not a real ATS score and not a hiring decision.
          </p>
        </div>
      </section>

      {/* Features */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <div className="mx-auto max-w-2xl text-center">
          <h2 className="text-2xl font-bold text-slate-900 sm:text-3xl">Everything you need to improve your match</h2>
          <p className="mt-3 text-slate-500">Transparent scoring, real evidence, and suggestions you stay in control of.</p>
        </div>
        <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map((f) => (
            <Card key={f.title} className="p-5 transition-shadow hover:shadow-lift">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-50">
                <f.icon className="h-5 w-5 text-accent-600" />
              </div>
              <h3 className="mt-3 text-sm font-semibold text-slate-900">{f.title}</h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-500">{f.text}</p>
            </Card>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section className="border-y border-slate-100 bg-slate-50/70">
        <div className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
          <h2 className="text-2xl font-bold text-slate-900 sm:text-3xl">How it works</h2>
          <div className="mt-10 grid gap-6 md:grid-cols-3">
            {STEPS.map((s) => (
              <div key={s.n} className="relative">
                <div className="text-3xl font-black text-accent-200">{s.n}</div>
                <h3 className="mt-2 text-base font-semibold text-slate-900">{s.title}</h3>
                <p className="mt-1.5 text-sm text-slate-500">{s.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Example */}
      <section className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <div className="grid items-center gap-8 lg:grid-cols-2">
          <div>
            <h2 className="text-2xl font-bold text-slate-900 sm:text-3xl">Example analysis</h2>
            <p className="mt-3 text-slate-500">
              Run the bundled sample resume against a sample job description. This calls the real API —
              no hardcoded results.
            </p>
            <ul className="mt-5 space-y-2.5 text-sm text-slate-600">
              {['Overall job-match and ATS keyword scores', 'Matched vs missing technical skills', 'Section-level semantic similarity', 'Evidence-backed bullet rewrites'].map((t) => (
                <li key={t} className="flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-emerald-500" /> {t}
                </li>
              ))}
            </ul>
            <div className="mt-6 flex gap-3">
              <Button icon={ArrowRight} onClick={() => navigate('analyze')}>Analyze my resume</Button>
              <Button variant="secondary" loading={analyzing} disabled={!sample} onClick={runExample}>Run example</Button>
            </div>
          </div>
          <Card className="p-5">
            {sample ? (
              <div className="space-y-4">
                <div className="flex items-center gap-2 text-sm font-medium text-slate-700">
                  <FileText className="h-4 w-4 text-accent-600" /> {sample.resume_name}
                </div>
                <div>
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">Job title</p>
                  <p className="text-sm text-slate-700">{sample.job_title}</p>
                </div>
                <div>
                  <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-400">Job description</p>
                  <p className="line-clamp-6 whitespace-pre-wrap text-sm text-slate-600">{sample.job_description}</p>
                </div>
              </div>
            ) : sampleError ? (
              <p className="text-sm text-rose-600">Could not load the sample. Start the backend and try again.</p>
            ) : (
              <div className="flex items-center gap-2 text-sm text-slate-500"><Spinner /> Loading sample…</div>
            )}
          </Card>
        </div>
      </section>

      <footer className="border-t border-slate-100 py-8">
        <div className="mx-auto max-w-6xl px-4 text-center text-xs text-slate-400 sm:px-6">
          ResumeAI · Hybrid resume analysis · Scores are heuristics, not hiring decisions.
        </div>
      </footer>
    </div>
  );
}