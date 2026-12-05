import React from "react";
export default function SkillGapMatrix({ result }) {
  const matched = result?.matched_skills || [];
  const missing = result?.missing_skills || [];
  return (
    <div className="bg-white rounded shadow p-4">
      <div className="flex flex-wrap gap-2 mb-2">{matched.map((s,i)=><span key={i} className="bg-green-100 text-green-800 px-2 py-1 rounded text-xs">{s}</span>)}</div>
      <div className="flex flex-wrap gap-2">{missing.map((s,i)=><span key={i} className="bg-red-100 text-red-800 px-2 py-1 rounded text-xs">{s}</span>)}</div>
    </div>
  );
}
