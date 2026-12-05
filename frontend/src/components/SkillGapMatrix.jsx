import React from "react";
export default function SkillGapMatrix({ result }) {
  const gaps = result?.skill_gaps || {};
  const groups = [["Matched skills", gaps.matched_skills || [], "bg-green-100 text-green-800"], ["Missing skills", gaps.missing_skills || [], "bg-red-100 text-red-800"], ["Recommended skills", gaps.recommended_skills || [], "bg-blue-100 text-blue-800"]];
  return <div className="bg-white rounded shadow p-4 space-y-4">
    {groups.map(([title, skills, style]) => <section key={title}><h3 className="font-semibold mb-2">{title}</h3><div className="flex flex-wrap gap-2">
      {skills.length ? skills.map(skill => <span key={skill} className={`${style} px-2 py-1 rounded text-xs`}>{skill}</span>) : <span className="text-sm text-gray-500">No items returned</span>}
    </div></section>)}
  </div>;
}
