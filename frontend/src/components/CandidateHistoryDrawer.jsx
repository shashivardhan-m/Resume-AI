import React from "react";
export default function CandidateHistoryDrawer({ open, onClose, items }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 bg-black/30" onClick={onClose}>
      <div className="absolute right-0 top-0 h-full w-80 bg-white p-4 overflow-y-auto" onClick={e=>e.stopPropagation()}>
        <button onClick={onClose} className="mb-2">Close</button>
        {items.map((it,i)=><div key={i} className="text-sm border-b py-2">{it.id||i}</div>)}
      </div>
    </div>
  );
}
