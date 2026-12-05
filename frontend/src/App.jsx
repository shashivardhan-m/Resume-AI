import React, { useState } from "react";
import ResumeUploadZone from "./components/ResumeUploadZone";
import JobDescriptionForm from "./components/JobDescriptionForm";
import ScoreBreakdownDashboard from "./components/ScoreBreakdownDashboard";
import SkillGapMatrix from "./components/SkillGapMatrix";
import BulletRewriterPanel from "./components/BulletRewriterPanel";
import CandidateHistoryDrawer from "./components/CandidateHistoryDrawer";
import { analyzeResume, getHistory } from "./services/api";

export default function App() {
  const [file, setFile] = useState(null);
  const [jobDescription, setJobDescription] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [history, setHistory] = useState([]);

  const handleAnalyze = async () => {
    setLoading(true); setError(null);
    try {
      const data = await analyzeResume(file, jobDescription);
      setResult(data);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  };

  const openHistory = async () => {
    setHistoryOpen(true);
    try { setHistory(await getHistory()); } catch {}
  };

  return (
    <div className="min-h-screen bg-gray-50 p-4">
      <div className="max-w-6xl mx-auto grid gap-4 md:grid-cols-2">
        <ResumeUploadZone file={file} setFile={setFile} />
        <JobDescriptionForm value={jobDescription} onChange={setJobDescription} />
      </div>
      <div className="max-w-6xl mx-auto mt-4">
        <button onClick={handleAnalyze} className="px-4 py-2 bg-blue-600 text-white rounded" disabled={loading}>
          {loading ? "Analyzing..." : "Analyze"}
        </button>
        {error && <p className="text-red-600 mt-2">{error}</p>}
      </div>
      {result && (
        <div className="max-w-6xl mx-auto mt-6 grid gap-4">
          <ScoreBreakdownDashboard result={result} />
          <SkillGapMatrix result={result} />
          <BulletRewriterPanel result={result} />
        </div>
      )}
      <button onClick={openHistory} className="fixed bottom-4 right-4 px-4 py-2 bg-gray-800 text-white rounded">History</button>
      <CandidateHistoryDrawer open={historyOpen} onClose={() => setHistoryOpen(false)} items={history} />
    </div>
  );
}
