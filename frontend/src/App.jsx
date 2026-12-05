import React, { useState } from "react";
export default function App() {
  const [loading, setLoading] = useState(false);
  return (
    <div className="min-h-screen bg-gray-50 p-4">
      <h1 className="text-2xl font-bold mb-4">Resume AI</h1>
      {loading && <div className="animate-pulse h-8 bg-gray-200 rounded" />}
    </div>
  );
}
