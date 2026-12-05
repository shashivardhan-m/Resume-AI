const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";
async function request(path, options = {}) {
  const res = await fetch(`${BASE}${path}`, options);
  if (!res.ok) {
    const err = await res.text();
    throw new Error(err || res.statusText);
  }
  return res.json();
}
export const api = {
  evaluate: (formData) => request("/evaluate", { method: "POST", body: formData }),
  history: () => request("/history"),
};
