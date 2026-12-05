const BASE = import.meta.env.VITE_API_URL || '';

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    let msg = res.statusText || `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data && data.detail) msg = data.detail;
    } catch {
      /* response was not JSON */
    }
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export async function getHealth() {
  return request('/api/health');
}

export async function getSample() {
  return request('/api/sample');
}

export async function getUsage() {
  return request('/api/gemini/usage');
}

export async function analyzeResume({ file, resumeText, jobDescription, jobTitle }) {
  const fd = new FormData();
  if (file) fd.append('file', file);
  if (resumeText) fd.append('resume_text', resumeText);
  if (jobDescription) fd.append('job_description', jobDescription);
  if (jobTitle) fd.append('job_title', jobTitle);
  return request('/api/analyze', { method: 'POST', body: fd });
}

export async function hybridMatch({ file, resumeText, jobDescription }) {
  const fd = new FormData();
  if (file) fd.append('file', file);
  if (resumeText) fd.append('resume_text', resumeText);
  if (jobDescription) fd.append('job_description', jobDescription);
  return request('/api/hybrid-match', { method: 'POST', body: fd });
}

export async function getHistory() {
  return request('/api/history');
}

export async function getAnalysisDetail(id) {
  return request(`/api/history/${id}`);
}

export async function deleteAnalysis(id) {
  return request(`/api/history/${id}`, { method: 'DELETE' });
}