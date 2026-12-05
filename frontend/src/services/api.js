const BASE = import.meta.env.VITE_API_URL || "";
async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    let msg = res.statusText;
    try { const d = await res.json(); msg = d.detail || msg; } catch {}
    throw new Error(msg);
  }
  return res.json();
}
export async function analyzeResume(file, jobDescription) {
  const fd = new FormData();
  if (file) fd.append("file", file);
  if (jobDescription) fd.append("job_description", jobDescription);
  return request("/api/analyze", { method: "POST", body: fd });
}
export async function getHistory() { return request("/api/history"); }
export default { analyzeResume, getHistory };
