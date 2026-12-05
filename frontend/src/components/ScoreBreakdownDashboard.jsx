import React from "react";
export default function ScoreBreakdownDashboard({ result }) {
  const sections = result?.section_scores || {};
  const metrics = [
    ["Overall score", result?.overall_score],
    ["ATS similarity", result?.ats_score],
    ["Impact & metrics", sections.impact_and_metrics],
    ["Skills alignment", sections.skills_alignment],
    ["Structure & formatting", sections.structure_and_formatting],
    ["Role relevance", sections.role_relevance],
  ];
  return <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
    {metrics.map(([label, value]) => <div key={label} className="bg-white rounded shadow p-3 text-center">
      <div className="text-2xl font-bold">{value == null ? "—" : `${Math.round(value)}${label === "ATS similarity" ? "%" : "/100"}`}</div>
      <div className="text-xs text-gray-500">{label}</div>
    </div>)}
  </div>;
}
