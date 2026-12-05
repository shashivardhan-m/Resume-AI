const BASE = import.meta.env.VITE_API_URL || '';
const TOKEN_KEY = 'resume_ai_token';

export function getToken() {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* ignore quota errors */
  }
}

function authHeaders(extra = {}) {
  const token = getToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : extra;
}

async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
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

export async function register(email, password) {
  const data = await request('/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  setToken(data.access_token);
  return data;
}

export async function login(email, password) {
  const data = await request('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  setToken(data.access_token);
  return data;
}

export function logout() {
  setToken(null);
}

export async function getMe() {
  return request('/api/auth/me');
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

export async function clearHistory() {
  return request('/api/history', { method: 'DELETE' });
}

export async function downloadReport(id) {
  const res = await fetch(`${BASE}/api/history/${id}/report.pdf`, {
    headers: authHeaders(),
  });
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data && data.detail) msg = data.detail;
    } catch {
      /* not JSON */
    }
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return res.blob();
}