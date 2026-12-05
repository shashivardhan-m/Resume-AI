import React from "react";
export default function BulletRewriterPanel({ result }) {
  const bullets = result?.rewritten_bullets || [];
  return (
    <div className="bg-white rounded shadow p-4 space-y-2">
      {bullets.map((b,i)=>(
        <div key={i} className="grid md:grid-cols-2 gap-2 border-b pb-2">
          <p className="text-sm text-gray-600">{b.original}</p>
          <p className="text-sm text-green-700">{b.improved}</p>
        </div>
      ))}
    </div>
  );
}
