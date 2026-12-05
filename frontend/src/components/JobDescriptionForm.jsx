import React from "react";
export default function JobDescriptionForm({ value, onChange }) {
  return (
    <div>
      <textarea className="w-full border rounded p-2" rows={6} value={value} onChange={(e)=>onChange(e.target.value)} />
      <p className="text-xs text-gray-500">{value.length} chars</p>
    </div>
  );
}
