export function cn(...classes) {
  return classes.filter(Boolean).join(' ');
}

export function clamp(value, min = 0, max = 100) {
  return Math.min(max, Math.max(min, value));
}

export function formatDate(value) {
  if (!value) return '';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

export function scoreTone(score) {
  if (score == null) return 'slate';
  if (score >= 75) return 'emerald';
  if (score >= 50) return 'accent';
  if (score >= 30) return 'amber';
  return 'rose';
}

export function downloadText(filename, text, mime = 'text/markdown') {
  const blob = new Blob([text], { type: `${mime};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export const ACCEPTED_EXTENSIONS = ['.pdf', '.docx', '.txt', '.md'];
export const MAX_FILE_BYTES = 10 * 1024 * 1024;

export function validateFile(file) {
  if (!file) return 'No file selected.';
  const name = (file.name || '').toLowerCase();
  const ok = ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
  if (!ok) return 'Unsupported file type. Use PDF, DOCX, TXT or MD.';
  if (file.size > MAX_FILE_BYTES) return 'File is larger than 10 MB.';
  if (file.size === 0) return 'File is empty.';
  return null;
}