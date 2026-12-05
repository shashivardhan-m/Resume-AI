import React from "react";
export default function ScoreBreakdownDashboard({ result }) {
  const s = result || {};
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      {["overall_score","keyword_match_score","semantic_similarity_score","formatting_score"].map(k=>(
        <div key={k} className="bg-white rounded shadow p-3 text-center">
          <div className="text-2xl font-bold">{Math.round(s[k]||0)}</div>
          <div className="text-xs text-gray-500">{k.replace(/_/g," ")}</div>
        </div>
      ))}
    </div>
  );
}
