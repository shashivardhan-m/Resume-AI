import React, { useState, useEffect } from 'react';
import {
  FileText,
  Upload,
  CheckCircle,
  AlertTriangle,
  Sparkles,
  ArrowRight,
  Copy,
  Check,
  TrendingUp,
  Award,
  Layers,
  Clock,
  Trash2,
  Users,
  Search,
  ExternalLink,
  RefreshCw,
  FileCheck
} from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('analyze'); // 'analyze' | 'batch' | 'history'
  const [file, setFile] = useState(null);
  const [resumeText, setResumeText] = useState('');
  const [useTextMode, setUseTextMode] = useState(false);
  const [jobDescription, setJobDescription] = useState('');
  const [jobTitle, setJobTitle] = useState('');
  const [loading, setLoading] = useState(false);
  const [loadingStage, setLoadingStage] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [copiedIndex, setCopiedIndex] = useState(null);
  const [health, setHealth] = useState({ gemini_api_configured: false, model: 'gemini-4-hydrogen' });

  // History state
  const [history, setHistory] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  // Batch mode state
  const [batchFiles, setBatchFiles] = useState([]);
  const [batchJd, setBatchJd] = useState('');
  const [batchLoading, setBatchLoading] = useState(false);
  const [batchResults, setBatchResults] = useState(null);

  // Check health on mount
  useEffect(() => {
    fetchHealth();
  }, []);

  const fetchHealth = async () => {
    try {
      const res = await fetch('/api/health');
      if (res.ok) {
        const data = await res.json();
        setHealth(data);
      }
    } catch (e) {
      console.warn('API health check error:', e);
    }
  };

  const fetchHistory = async () => {
    setLoadingHistory(true);
    try {
      const res = await fetch('/api/history');
      if (res.ok) {
        const data = await res.json();
        setHistory(data);
      }
    } catch (e) {
      console.error('Failed to load history:', e);
    } finally {
      setLoadingHistory(false);
    }
  };

  const loadSampleData = async () => {
    try {
      const res = await fetch('/api/sample');
      if (res.ok) {
        const data = await res.json();
        setJobTitle(data.job_title || 'Senior Software Engineer');
        setJobDescription(data.job_description || '');
        setResumeText(data.resume_text || '');
        setUseTextMode(true);
        setFile(null);
      }
    } catch (e) {
      setError('Could not load sample data.');
    }
  };

  const handleAnalyze = async (e) => {
    e.preventDefault();
    setError(null);
    if (!file && (!resumeText || !resumeText.strip?.() && !resumeText.trim())) {
      setError('Please upload a resume file (PDF/DOCX) or paste resume text.');
      return;
    }

    setLoading(true);
    setLoadingStage('Extracting document text...');

    try {
      const formData = new FormData();
      if (file && !useTextMode) {
        formData.append('file', file);
      } else {
        formData.append('resume_text', resumeText);
      }

      if (jobDescription.trim()) {
        formData.append('job_description', jobDescription.trim());
      }
      if (jobTitle.trim()) {
        formData.append('job_title', jobTitle.trim());
      }

      setLoadingStage('Calculating ATS keywords & running Gemini AI reasoning...');

      const response = await fetch('/api/analyze', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || 'Analysis request failed.');
      }

      const data = await response.json();
      setResult(data);
      window.scrollTo({ top: 400, behavior: 'smooth' });
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      setLoadingStage('');
    }
  };

  const handleBatchAnalyze = async (e) => {
    e.preventDefault();
    if (batchFiles.length === 0) {
      setError('Please select at least one resume file.');
      return;
    }
    if (!batchJd.trim()) {
      setError('Please provide a job description for batch evaluation.');
      return;
    }

    setBatchLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      for (let i = 0; i < batchFiles.length; i++) {
        formData.append('files', batchFiles[i]);
      }
      formData.append('job_description', batchJd);

      const res = await fetch('/api/analyze-batch', {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || 'Batch analysis failed.');
      }

      const data = await res.json();
      setBatchResults(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setBatchLoading(false);
    }
  };

  const viewHistoryItem = async (id) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/history/${id}`);
      if (res.ok) {
        const data = await res.json();
        setResult(data);
        setActiveTab('analyze');
        window.scrollTo({ top: 400, behavior: 'smooth' });
      }
    } catch (e) {
      setError('Failed to load past analysis.');
    } finally {
      setLoading(false);
    }
  };

  const deleteHistoryItem = async (id) => {
    try {
      const res = await fetch(`/api/history/${id}`, { method: 'DELETE' });
      if (res.ok) {
        setHistory(history.filter((h) => h.id !== id));
      }
    } catch (e) {
      console.error(e);
    }
  };

  const copyRewrite = (text, index) => {
    navigator.clipboard.writeText(text);
    setCopiedIndex(index);
    setTimeout(() => setCopiedIndex(null), 2000);
  };

  // Helper for score gauge color
  const getScoreColor = (score) => {
    if (score >= 80) return 'text-emerald-600 stroke-emerald-500';
    if (score >= 68) return 'text-blue-600 stroke-blue-500';
    if (score >= 50) return 'text-amber-500 stroke-amber-500';
    return 'text-rose-600 stroke-rose-500';
  };

  const getScoreBadge = (score) => {
    if (score >= 85) return { label: 'Top Tier Fit', bg: 'bg-emerald-100 text-emerald-800 border-emerald-200' };
    if (score >= 70) return { label: 'Strong Contender', bg: 'bg-blue-100 text-blue-800 border-blue-200' };
    if (score >= 55) return { label: 'Moderate Match', bg: 'bg-amber-100 text-amber-800 border-amber-200' };
    return { label: 'Needs Optimization', bg: 'bg-rose-100 text-rose-800 border-rose-200' };
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-800 flex flex-col">
      {/* Top Navigation Bar */}
      <header className="bg-white border-b border-slate-200 sticky top-0 z-40 shadow-sm">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-brand-600 to-indigo-600 flex items-center justify-center text-white shadow-md shadow-brand-500/20">
              <FileCheck className="w-6 h-6" />
            </div>
            <div>
              <div className="flex items-center space-x-2">
                <span className="font-bold text-lg text-slate-900 tracking-tight">AI Resume Analyzer</span>
                <span className="text-[10px] font-semibold tracking-wider uppercase px-2 py-0.5 rounded-full bg-brand-50 text-brand-700 border border-brand-200">
                  Gemini API
                </span>
              </div>
              <p className="text-xs text-slate-500 hidden sm:block">
                Automated Scoring • STAR Bullet Rewrites • Skill Gaps • ATS Keywords
              </p>
            </div>
          </div>

          <div className="flex items-center space-x-4">
            {/* Status indicator */}
            <div className="hidden md:flex items-center space-x-1.5 px-3 py-1 rounded-full text-xs font-medium bg-slate-100 border border-slate-200">
              <span className={`w-2 h-2 rounded-full ${health.gemini_api_configured ? 'bg-emerald-500 animate-pulse' : 'bg-amber-400'}`}></span>
              <span className="text-slate-600">
                {health.gemini_api_configured ? `Gemini Active (${health.model})` : 'Demo / Heuristic Mode'}
              </span>
            </div>

            {/* Navigation Tabs */}
            <nav className="flex items-center space-x-1 bg-slate-100 p-1 rounded-lg text-sm font-medium">
              <button
                onClick={() => setActiveTab('analyze')}
                className={`px-3 py-1.5 rounded-md transition-all ${
                  activeTab === 'analyze'
                    ? 'bg-white text-brand-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Analyze
              </button>
              <button
                onClick={() => {
                  setActiveTab('batch');
                  setError(null);
                }}
                className={`px-3 py-1.5 rounded-md transition-all ${
                  activeTab === 'batch'
                    ? 'bg-white text-brand-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Batch (Recruiters)
              </button>
              <button
                onClick={() => {
                  setActiveTab('history');
                  fetchHistory();
                  setError(null);
                }}
                className={`px-3 py-1.5 rounded-md transition-all ${
                  activeTab === 'history'
                    ? 'bg-white text-brand-700 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                History
              </button>
            </nav>
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {/* Error Notification */}
        {error && (
          <div className="mb-6 p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 flex items-start space-x-3 shadow-sm">
            <AlertTriangle className="w-5 h-5 text-rose-600 mt-0.5 flex-shrink-0" />
            <div className="flex-1 text-sm">{error}</div>
            <button onClick={() => setError(null)} className="text-rose-500 hover:text-rose-700 text-xs font-semibold">
              Dismiss
            </button>
          </div>
        )}

        {/* ========================================================
            TAB 1: SINGLE RESUME ANALYSIS
        ======================================================== */}
        {activeTab === 'analyze' && (
          <div className="space-y-8">
            {/* Input Card */}
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-6 border-b border-slate-100 mb-6 gap-4">
                <div>
                  <h2 className="text-xl font-bold text-slate-900">Upload Resume & Target Role</h2>
                  <p className="text-sm text-slate-500 mt-0.5">
                    Upload your resume to receive an executive score, skill gaps, and 3 STAR-formatted bullet rewrites.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={loadSampleData}
                  className="inline-flex items-center space-x-2 px-3.5 py-2 rounded-lg text-xs font-semibold text-brand-700 bg-brand-50 hover:bg-brand-100 border border-brand-200 transition-colors shadow-sm self-start sm:self-auto"
                >
                  <Sparkles className="w-4 h-4" />
                  <span>Load Sample Data</span>
                </button>
              </div>

              <form onSubmit={handleAnalyze} className="space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                  {/* Left Column: Resume Input */}
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <label className="text-sm font-semibold text-slate-800 flex items-center space-x-1.5">
                        <FileText className="w-4 h-4 text-brand-600" />
                        <span>Resume Document</span>
                      </label>
                      <button
                        type="button"
                        onClick={() => setUseTextMode(!useTextMode)}
                        className="text-xs text-brand-600 hover:text-brand-800 font-medium"
                      >
                        {useTextMode ? 'Switch to File Upload' : 'Switch to Paste Text'}
                      </button>
                    </div>

                    {!useTextMode ? (
                      <div className="relative">
                        <label className="flex flex-col items-center justify-center w-full h-48 border-2 border-dashed border-slate-300 rounded-xl cursor-pointer bg-slate-50/60 hover:bg-slate-50 hover:border-brand-500 transition-all p-4">
                          <div className="flex flex-col items-center justify-center pt-5 pb-6 text-center">
                            <div className="w-12 h-12 rounded-full bg-brand-50 text-brand-600 flex items-center justify-center mb-3">
                              <Upload className="w-6 h-6" />
                            </div>
                            {file ? (
                              <>
                                <p className="text-sm font-semibold text-slate-800">{file.name}</p>
                                <p className="text-xs text-slate-500 mt-1">
                                  {(file.size / 1024).toFixed(1)} KB • Ready for analysis
                                </p>
                              </>
                            ) : (
                              <>
                                <p className="text-sm font-medium text-slate-700">
                                  <span className="font-semibold text-brand-600">Click to upload</span> or drag and drop
                                </p>
                                <p className="text-xs text-slate-500 mt-1">PDF or DOCX (Max 10MB)</p>
                              </>
                            )}
                          </div>
                          <input
                            type="file"
                            accept=".pdf,.docx,.txt"
                            onChange={(e) => setFile(e.target.files[0] || null)}
                            className="hidden"
                          />
                        </label>
                      </div>
                    ) : (
                      <textarea
                        rows={7}
                        value={resumeText}
                        onChange={(e) => setResumeText(e.target.value)}
                        placeholder="Paste the full text of the resume here..."
                        className="w-full text-xs font-mono p-3.5 rounded-xl border border-slate-300 focus:ring-2 focus:ring-brand-500 focus:border-brand-500 outline-none transition-all"
                      />
                    )}
                  </div>

                  {/* Right Column: Job Description */}
                  <div className="space-y-4">
                    <div className="flex items-center justify-between">
                      <label className="text-sm font-semibold text-slate-800 flex items-center space-x-1.5">
                        <Layers className="w-4 h-4 text-indigo-600" />
                        <span>Job Description & Role (Optional, Recommended)</span>
                      </label>
                    </div>

                    <input
                      type="text"
                      placeholder="Target Role / Job Title (e.g. Senior Software Engineer)"
                      value={jobTitle}
                      onChange={(e) => setJobTitle(e.target.value)}
                      className="w-full text-sm px-3.5 py-2.5 rounded-xl border border-slate-300 focus:ring-2 focus:ring-brand-500 focus:border-brand-500 outline-none"
                    />

                    <textarea
                      rows={5}
                      value={jobDescription}
                      onChange={(e) => setJobDescription(e.target.value)}
                      placeholder="Paste the target job description requirements, responsibilities, and qualifications..."
                      className="w-full text-sm p-3.5 rounded-xl border border-slate-300 focus:ring-2 focus:ring-brand-500 focus:border-brand-500 outline-none transition-all"
                    />
                  </div>
                </div>

                <div className="flex items-center justify-end pt-4 border-t border-slate-100">
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex items-center space-x-2 px-6 py-3 rounded-xl bg-gradient-to-r from-brand-600 to-indigo-600 text-white font-medium text-sm shadow-md shadow-brand-500/25 hover:from-brand-700 hover:to-indigo-700 focus:ring-4 focus:ring-brand-200 transition-all disabled:opacity-60 cursor-pointer"
                  >
                    {loading ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>{loadingStage || 'Processing...'}</span>
                      </>
                    ) : (
                      <>
                        <Sparkles className="w-4 h-4" />
                        <span>Analyze Resume with Gemini AI</span>
                        <ArrowRight className="w-4 h-4 ml-1" />
                      </>
                    )}
                  </button>
                </div>
              </form>
            </div>

            {/* Results Presentation Section */}
            {result && (
              <div id="results-view" className="space-y-8 animate-fadeIn">
                {/* Demo Mode Notice if applicable */}
                {result.demo_mode && (
                  <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-900 text-sm flex items-center justify-between">
                    <div className="flex items-center space-x-3">
                      <AlertTriangle className="w-5 h-5 text-amber-600 flex-shrink-0" />
                      <span>
                        <strong>Demo Mode:</strong> {result.message || 'Displaying heuristic evaluation.'} Add your{' '}
                        <code className="bg-amber-100 px-1 py-0.5 rounded text-xs">GEMINI_API_KEY</code> to{' '}
                        <code className="bg-amber-100 px-1 py-0.5 rounded text-xs">.env</code> to activate live Gemini reasoning!
                      </span>
                    </div>
                  </div>
                )}

                {/* Score Hero Card */}
                <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8">
                  <div className="flex flex-col lg:flex-row items-center gap-8">
                    {/* Circular Score Gauge */}
                    <div className="flex flex-col items-center justify-center flex-shrink-0">
                      <div className="relative w-36 h-36 flex items-center justify-center">
                        <svg className="w-full h-full transform -rotate-90" viewBox="0 0 100 100">
                          <circle
                            cx="50"
                            cy="50"
                            r="42"
                            className="stroke-slate-100"
                            strokeWidth="10"
                            fill="transparent"
                          />
                          <circle
                            cx="50"
                            cy="50"
                            r="42"
                            className={getScoreColor(result.overall_score)}
                            strokeWidth="10"
                            strokeDasharray={264}
                            strokeDashoffset={264 - (264 * result.overall_score) / 100}
                            strokeLinecap="round"
                            fill="transparent"
                            style={{ transition: 'stroke-dashoffset 1s ease-in-out' }}
                          />
                        </svg>
                        <div className="absolute flex flex-col items-center justify-center text-center">
                          <span className="text-4xl font-extrabold text-slate-900 tracking-tight">
                            {result.overall_score}
                          </span>
                          <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                            out of 100
                          </span>
                        </div>
                      </div>

                      <div className="mt-3 text-center">
                        <span
                          className={`inline-block px-3 py-1 rounded-full text-xs font-bold border ${
                            getScoreBadge(result.overall_score).bg
                          }`}
                        >
                          {getScoreBadge(result.overall_score).label}
                        </span>
                      </div>
                    </div>

                    {/* Executive Summary & Badges */}
                    <div className="flex-1 space-y-4">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-slate-100 text-slate-700">
                          File: {result.file_name}
                        </span>
                        {result.ats_score !== null && result.ats_score !== undefined && (
                          <span className="text-xs font-semibold px-2.5 py-1 rounded-md bg-indigo-50 text-indigo-700 border border-indigo-200 flex items-center space-x-1">
                            <TrendingUp className="w-3.5 h-3.5" />
                            <span>ATS Keyword Match: {result.ats_score}%</span>
                          </span>
                        )}
                        {result.created_at && (
                          <span className="text-xs text-slate-400 flex items-center space-x-1 ml-auto">
                            <Clock className="w-3.5 h-3.5" />
                            <span>{result.created_at}</span>
                          </span>
                        )}
                      </div>

                      <div>
                        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-500 mb-1">
                          Executive Recruiter Summary
                        </h3>
                        <p className="text-slate-700 text-sm leading-relaxed bg-slate-50 p-4 rounded-xl border border-slate-100">
                          {result.summary}
                        </p>
                      </div>

                      {/* Standout Strengths */}
                      {result.key_strengths && result.key_strengths.length > 0 && (
                        <div>
                          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2">
                            Key Profile Strengths
                          </h4>
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                            {result.key_strengths.map((str, idx) => (
                              <div
                                key={idx}
                                className="flex items-start space-x-2 text-xs text-slate-700 bg-white p-2.5 rounded-lg border border-slate-200"
                              >
                                <CheckCircle className="w-4 h-4 text-emerald-500 flex-shrink-0 mt-0.5" />
                                <span>{str}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Section Breakdown Progress Bars */}
                  {result.section_scores && (
                    <div className="mt-8 pt-6 border-t border-slate-100 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
                      <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
                          <span>Impact & Metrics</span>
                          <span>{result.section_scores.impact_and_metrics}%</span>
                        </div>
                        <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                          <div
                            className="bg-brand-500 h-2 rounded-full transition-all duration-700"
                            style={{ width: `${result.section_scores.impact_and_metrics}%` }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
                          <span>Skills Alignment</span>
                          <span>{result.section_scores.skills_alignment}%</span>
                        </div>
                        <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                          <div
                            className="bg-indigo-500 h-2 rounded-full transition-all duration-700"
                            style={{ width: `${result.section_scores.skills_alignment}%` }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
                          <span>Structure & Flow</span>
                          <span>{result.section_scores.structure_and_formatting}%</span>
                        </div>
                        <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                          <div
                            className="bg-emerald-500 h-2 rounded-full transition-all duration-700"
                            style={{ width: `${result.section_scores.structure_and_formatting}%` }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between text-xs font-semibold text-slate-700 mb-1.5">
                          <span>Role Relevance</span>
                          <span>{result.section_scores.role_relevance}%</span>
                        </div>
                        <div className="w-full bg-slate-100 h-2 rounded-full overflow-hidden">
                          <div
                            className="bg-purple-500 h-2 rounded-full transition-all duration-700"
                            style={{ width: `${result.section_scores.role_relevance}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                {/* Skill Gap Analysis Card */}
                {result.skill_gaps && (
                  <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8 space-y-6">
                    <div className="flex items-center space-x-2">
                      <Award className="w-5 h-5 text-brand-600" />
                      <h3 className="text-lg font-bold text-slate-900">Skill Gap Analysis</h3>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      {/* Matched Skills */}
                      <div className="space-y-3 p-4 rounded-xl bg-emerald-50/50 border border-emerald-100">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-emerald-800 uppercase tracking-wider flex items-center space-x-1.5">
                            <CheckCircle className="w-4 h-4 text-emerald-600" />
                            <span>Matched Skills ({result.skill_gaps.matched_skills.length})</span>
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {result.skill_gaps.matched_skills.map((skill, i) => (
                            <span
                              key={i}
                              className="px-3 py-1 bg-white border border-emerald-200 text-emerald-800 rounded-lg text-xs font-semibold shadow-xs"
                            >
                              ✓ {skill}
                            </span>
                          ))}
                          {result.skill_gaps.matched_skills.length === 0 && (
                            <span className="text-xs text-slate-500 italic">No direct overlap identified.</span>
                          )}
                        </div>
                      </div>

                      {/* Missing Skills */}
                      <div className="space-y-3 p-4 rounded-xl bg-rose-50/50 border border-rose-100">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold text-rose-800 uppercase tracking-wider flex items-center space-x-1.5">
                            <AlertTriangle className="w-4 h-4 text-rose-600" />
                            <span>Missing / Desired Skills ({result.skill_gaps.missing_skills.length})</span>
                          </span>
                        </div>
                        <div className="flex flex-wrap gap-2">
                          {result.skill_gaps.missing_skills.map((skill, i) => (
                            <span
                              key={i}
                              className="px-3 py-1 bg-white border border-rose-200 text-rose-800 rounded-lg text-xs font-semibold shadow-xs"
                            >
                              + {skill}
                            </span>
                          ))}
                          {result.skill_gaps.missing_skills.length === 0 && (
                            <span className="text-xs text-slate-500 italic">All target skills represented!</span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                {/* Before & After Bullet Rewrites */}
                {result.bullet_rewrites && result.bullet_rewrites.length > 0 && (
                  <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8 space-y-6">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                      <div>
                        <div className="flex items-center space-x-2">
                          <Sparkles className="w-5 h-5 text-brand-600" />
                          <h3 className="text-lg font-bold text-slate-900">
                            High-Impact Bullet Rewrites (STAR Method)
                          </h3>
                        </div>
                        <p className="text-xs text-slate-500 mt-1">
                          The 3 weakest bullet points found in the resume, redesigned with quantifiable metrics and active verbs.
                        </p>
                      </div>
                      <span className="text-xs font-semibold px-2.5 py-1 rounded-full bg-slate-100 text-slate-600 self-start sm:self-auto">
                        Top 3 Weakest Bullets
                      </span>
                    </div>

                    <div className="space-y-6">
                      {result.bullet_rewrites.map((rw, index) => (
                        <div
                          key={index}
                          className="p-5 rounded-xl border border-slate-200 bg-slate-50/50 hover:border-brand-200 transition-all space-y-4"
                        >
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-500 uppercase tracking-wider">
                              Bullet #{index + 1} • {rw.section || 'Experience'}
                            </span>
                            <button
                              onClick={() => copyRewrite(rw.rewrite, index)}
                              className="inline-flex items-center space-x-1.5 px-3 py-1 rounded-md text-xs font-medium text-brand-700 bg-white border border-slate-200 hover:border-brand-300 shadow-xs transition-colors"
                            >
                              {copiedIndex === index ? (
                                <>
                                  <Check className="w-3.5 h-3.5 text-emerald-600" />
                                  <span className="text-emerald-700">Copied!</span>
                                </>
                              ) : (
                                <>
                                  <Copy className="w-3.5 h-3.5 text-slate-500" />
                                  <span>Copy Rewrite</span>
                                </>
                              )}
                            </button>
                          </div>

                          {/* Before */}
                          <div className="space-y-1">
                            <span className="inline-block text-[11px] font-bold text-rose-700 uppercase tracking-wider bg-rose-50 px-2 py-0.5 rounded border border-rose-200">
                              Before (Weak)
                            </span>
                            <p className="text-xs text-slate-600 font-mono bg-white p-3 rounded-lg border border-slate-200">
                              {rw.original}
                            </p>
                          </div>

                          {/* After */}
                          <div className="space-y-1">
                            <span className="inline-block text-[11px] font-bold text-emerald-800 uppercase tracking-wider bg-emerald-50 px-2 py-0.5 rounded border border-emerald-200">
                              After (STAR Format • High Impact)
                            </span>
                            <p className="text-sm font-medium text-slate-900 bg-emerald-50/30 p-3.5 rounded-lg border border-emerald-200 leading-relaxed">
                              {rw.rewrite}
                            </p>
                          </div>

                          {/* Recruiter Rationale */}
                          <div className="text-xs text-slate-500 italic pl-1 border-l-2 border-brand-400">
                            <strong>Why this works:</strong> {rw.reason}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ========================================================
            TAB 2: RECRUITER BATCH MODE
        ======================================================== */}
        {activeTab === 'batch' && (
          <div className="space-y-8">
            <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8">
              <div className="pb-6 border-b border-slate-100 mb-6">
                <h2 className="text-xl font-bold text-slate-900 flex items-center space-x-2">
                  <Users className="w-5 h-5 text-indigo-600" />
                  <span>Recruiter Batch Mode</span>
                </h2>
                <p className="text-sm text-slate-500 mt-1">
                  Upload multiple candidate resumes to compare and rank them against a target job description.
                </p>
              </div>

              <form onSubmit={handleBatchAnalyze} className="space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
                  <div className="space-y-2">
                    <label className="text-sm font-semibold text-slate-800">Select Multiple Resumes</label>
                    <label className="flex flex-col items-center justify-center w-full h-44 border-2 border-dashed border-slate-300 rounded-xl cursor-pointer bg-slate-50/60 hover:bg-slate-50 hover:border-brand-500 transition-all p-4">
                      <Upload className="w-8 h-8 text-brand-600 mb-2" />
                      <p className="text-sm font-medium text-slate-700">
                        {batchFiles.length > 0 ? (
                          <span className="font-semibold text-brand-600">
                            {batchFiles.length} resume(s) selected
                          </span>
                        ) : (
                          'Click or drag resumes (PDF, DOCX, TXT)'
                        )}
                      </p>
                      <input
                        type="file"
                        multiple
                        accept=".pdf,.docx,.txt"
                        onChange={(e) => setBatchFiles(Array.from(e.target.files || []))}
                        className="hidden"
                      />
                    </label>
                  </div>

                  <div className="space-y-2">
                    <label className="text-sm font-semibold text-slate-800">Target Job Description</label>
                    <textarea
                      rows={6}
                      value={batchJd}
                      onChange={(e) => setBatchJd(e.target.value)}
                      placeholder="Paste the role qualifications and responsibilities..."
                      className="w-full text-sm p-3.5 rounded-xl border border-slate-300 focus:ring-2 focus:ring-brand-500 outline-none"
                    />
                  </div>
                </div>

                <div className="flex justify-end pt-4 border-t border-slate-100">
                  <button
                    type="submit"
                    disabled={batchLoading}
                    className="inline-flex items-center space-x-2 px-6 py-3 rounded-xl bg-indigo-600 text-white font-medium text-sm shadow-md hover:bg-indigo-700 transition-all cursor-pointer disabled:opacity-50"
                  >
                    {batchLoading ? (
                      <>
                        <RefreshCw className="w-4 h-4 animate-spin" />
                        <span>Evaluating Candidates...</span>
                      </>
                    ) : (
                      <>
                        <Users className="w-4 h-4" />
                        <span>Rank Batch Candidates</span>
                      </>
                    )}
                  </button>
                </div>
              </form>
            </div>

            {/* Batch Leaderboard Results */}
            {batchResults && (
              <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8 space-y-6">
                <h3 className="text-lg font-bold text-slate-900">Ranked Candidate Leaderboard</h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm text-slate-600">
                    <thead className="bg-slate-50 text-slate-700 text-xs uppercase font-semibold border-b border-slate-200">
                      <tr>
                        <th className="py-3 px-4">Rank</th>
                        <th className="py-3 px-4">Candidate / File</th>
                        <th className="py-3 px-4">Overall Score</th>
                        <th className="py-3 px-4">ATS Match</th>
                        <th className="py-3 px-4">Matched Skills</th>
                        <th className="py-3 px-4">Recruiter Summary</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {batchResults.map((item, idx) => (
                        <tr key={idx} className="hover:bg-slate-50/80 transition-colors">
                          <td className="py-3.5 px-4 font-bold text-slate-900">#{idx + 1}</td>
                          <td className="py-3.5 px-4 font-medium text-slate-900 flex items-center space-x-2">
                            <FileText className="w-4 h-4 text-brand-600" />
                            <span>{item.file_name}</span>
                          </td>
                          <td className="py-3.5 px-4">
                            <span className="font-bold text-brand-700 bg-brand-50 px-2 py-0.5 rounded border border-brand-200">
                              {item.overall_score}/100
                            </span>
                          </td>
                          <td className="py-3.5 px-4">
                            {item.ats_score ? `${item.ats_score}%` : '—'}
                          </td>
                          <td className="py-3.5 px-4">
                            <div className="flex flex-wrap gap-1">
                              {item.top_skills.map((s, si) => (
                                <span
                                  key={si}
                                  className="text-[10px] bg-emerald-50 text-emerald-800 border border-emerald-200 px-1.5 py-0.5 rounded"
                                >
                                  {s}
                                </span>
                              ))}
                            </div>
                          </td>
                          <td className="py-3.5 px-4 text-xs max-w-xs truncate">{item.summary}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ========================================================
            TAB 3: DATABASE HISTORY
        ======================================================== */}
        {activeTab === 'history' && (
          <div className="bg-white rounded-2xl border border-slate-200/80 shadow-sm p-6 sm:p-8 space-y-6">
            <div className="flex items-center justify-between pb-4 border-b border-slate-100">
              <div>
                <h2 className="text-xl font-bold text-slate-900">Analysis History</h2>
                <p className="text-sm text-slate-500 mt-0.5">
                  Stored evaluations in your local SQLite/PostgreSQL database.
                </p>
              </div>
              <button
                onClick={fetchHistory}
                className="inline-flex items-center space-x-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 transition-colors"
              >
                <RefreshCw className={`w-3.5 h-3.5 ${loadingHistory ? 'animate-spin' : ''}`} />
                <span>Refresh</span>
              </button>
            </div>

            {history.length === 0 ? (
              <div className="text-center py-12 text-slate-400 space-y-3">
                <FileText className="w-12 h-12 mx-auto text-slate-300" />
                <p className="text-sm">No resume analyses recorded yet.</p>
              </div>
            ) : (
              <div className="divide-y divide-slate-100">
                {history.map((item) => (
                  <div key={item.id} className="py-4 flex items-center justify-between hover:bg-slate-50/50 px-2 rounded-lg transition-colors">
                    <div className="space-y-1">
                      <div className="flex items-center space-x-2">
                        <span className="font-semibold text-slate-900 text-sm">{item.file_name}</span>
                        <span className="text-xs font-bold px-2 py-0.5 rounded bg-brand-50 text-brand-700 border border-brand-200">
                          {item.score}/100
                        </span>
                        {item.ats_score && (
                          <span className="text-xs font-medium px-2 py-0.5 rounded bg-slate-100 text-slate-600">
                            ATS: {item.ats_score}%
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-slate-500 max-w-xl line-clamp-1">{item.summary}</p>
                      <span className="text-[11px] text-slate-400">{item.created_at}</span>
                    </div>

                    <div className="flex items-center space-x-2">
                      <button
                        onClick={() => viewHistoryItem(item.id)}
                        className="px-3 py-1.5 rounded-lg text-xs font-medium text-brand-700 bg-brand-50 hover:bg-brand-100 transition-colors"
                      >
                        View Report
                      </button>
                      <button
                        onClick={() => deleteHistoryItem(item.id)}
                        className="p-1.5 rounded-lg text-slate-400 hover:text-rose-600 hover:bg-rose-50 transition-colors"
                        title="Delete"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-slate-200 py-6 text-center text-xs text-slate-500">
        <p>AI Resume Analyzer • Powered by FastAPI & Google Gemini API</p>
      </footer>
    </div>
  );
}
