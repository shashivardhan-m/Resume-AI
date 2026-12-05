import React from "react";

export default function CandidateHistoryDrawer({ open, onClose, items, onSelect }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 bg-black/30" onClick={onClose}>
      <div
        className="absolute right-0 top-0 h-full w-96 bg-white p-4 overflow-y-auto"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between mb-3">
          <h2 className="font-semibold">Analysis history</h2>
          <button onClick={onClose} className="text-sm text-gray-600">
            Close
          </button>
        </div>
        {items.length === 0 && <p className="text-sm text-gray-500">No analyses yet.</p>}
        {items.map((it) => (
          <button
            key={it.id}
            onClick={() => onSelect && onSelect(it.id)}
            className="w-full text-left border-b py-2 hover:bg-gray-50"
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium truncate">{it.file_name}</span>
              <span className="text-sm font-bold">{it.score ?? "—"}/100</span>
            </div>
            <div className="text-xs text-gray-500">
              {it.created_at}
              {it.ats_score != null ? ` · ATS ${Math.round(it.ats_score)}%` : ""}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}