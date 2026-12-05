const BASE = import.meta.env.VITE_API_URL || "";

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    let msg = res.statusText;
    try {
      const d = await res.json();
      msg = d.detail || msg;
    } catch {
      /* response was not JSON */
    }
    throw new Error(msg);
  }
  return res.json();
}

export async function analyzeResume(file, jobDescription, jobTitle) {
  const fd = new FormData();
  if (file) fd.append("file", file);
  if (jobDescription) fd.append("job_description", jobDescription);
  if (jobTitle) fd.append("job_title", jobTitle);
  return request("/api/analyze", { method: "POST", body: fd });
}

export async function getHistory() {
  return request("/api/history");
}

export async function getAnalysisDetail(id) {
  return request(`/api/history/${id}`);
}

export async function deleteAnalysis(id) {
  return request(`/api/history/${id}`, { method: "DELETE" });
}

export default { analyzeResume, getHistory, getAnalysisDetail, deleteAnalysis };