import React from "react";
export default function BulletRewriterPanel({ result }) {
  const bullets = result?.bullet_rewrites || [];
  return <section className="bg-white rounded shadow p-4 space-y-3"><h2 className="font-semibold">Resume bullet improvements</h2>
    {bullets.length ? bullets.map((b, i) => <article key={`${b.section || "section"}-${i}`} className="grid md:grid-cols-2 gap-3 border-b pb-3">
      <div><p className="text-xs font-semibold text-gray-500 mb-1">BEFORE</p><p className="text-sm">{b.original}</p></div>
      <div><p className="text-xs font-semibold text-green-700 mb-1">SUGGESTED VERSION</p><p className="text-sm">{b.rewrite}</p><p className="text-xs text-gray-500 mt-2">{b.reason}</p></div>
    </article>) : <p className="text-sm text-gray-500">No bullet rewrites returned.</p>}
  </section>;
}
