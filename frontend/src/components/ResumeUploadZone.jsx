import React from "react";
export default function ResumeUploadZone({ file, setFile }) {
  return (
    <div className="border-2 border-dashed border-gray-300 rounded-lg p-6 text-center">
      <input type="file" accept=".pdf,.docx,.txt" onChange={(e)=>setFile(e.target.files?.[0]||null)} />
      {file && <p className="mt-2 text-sm">{file.name}</p>}
    </div>
  );
}
