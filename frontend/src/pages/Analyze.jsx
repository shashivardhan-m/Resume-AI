import React, { useRef, useState } from 'react';
import { AlertCircle, FileText, Sparkles, UploadCloud, X } from 'lucide-react';
import { useApp } from '../state/AppContext';
import { Button, Card, CardContent, CardHeader, CardTitle, Field, Input, Textarea } from '../components/ui';
import { cn, validateFile } from '../lib/utils';

export default function Analyze() {
  const { runAnalysis, analyzing, error, result, navigate } = useApp();
  const [file, setFile] = useState(null);
  const [fileError, setFileError] = useState(null);
  const [jobTitle, setJobTitle] = useState('');
  const [jobDescription, setJobDescription] = useState('');
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  const accept = (f) => {
    if (!f) return;
    const err = validateFile(f);
    if (err) {
      setFileError(err);
      setFile(null);
      return;
    }
    setFileError(null);
    setFile(f);
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    accept(e.dataTransfer.files?.[0]);
  };

  const clearFile = () => {
    setFile(null);
    setFileError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  const submit = () => {
    if (!file) {
      setFileError('Please upload a resume first.');
      return;
    }
    runAnalysis({ file, jobDescription, jobTitle });
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-slate-900">New analysis</h2>
        <p className="mt-1 text-sm text-slate-500">Upload a resume and add the target role to get an explainable match.</p>
      </div>

      <Card>
        <CardHeader><CardTitle>Resume</CardTitle></CardHeader>
        <CardContent>
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            className={cn(
              'flex flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors',
              dragging ? 'border-accent-400 bg-accent-50/50' : 'border-slate-300 bg-slate-50/60',
              fileError && 'border-rose-300 bg-rose-50/40',
            )}
          >
            {file ? (
              <>
                <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-white shadow-soft">
                  <FileText className="h-6 w-6 text-accent-600" />
                </div>
                <div className="text-sm font-medium text-slate-800">{file.name}</div>
                <div className="text-xs text-slate-400">{(file.size / 1024).toFixed(1)} KB</div>
                <Button variant="ghost" size="sm" icon={X} onClick={clearFile}>Remove</Button>
              </>
            ) : (
              <>
                <div className="flex h-12 w-12 items-center justify-center rounded-xl bg-white shadow-soft">
                  <UploadCloud className="h-6 w-6 text-accent-600" />
                </div>
                <div className="text-sm font-medium text-slate-700">Drag & drop your resume here</div>
                <div className="text-xs text-slate-400">PDF, DOCX, TXT or MD · up to 10 MB</div>
                <Button variant="secondary" size="sm" onClick={() => inputRef.current?.click()}>Browse files</Button>
                <input
                  ref={inputRef}
                  type="file"
                  accept=".pdf,.docx,.txt,.md"
                  className="hidden"
                  onChange={(e) => accept(e.target.files?.[0])}
                />
              </>
            )}
          </div>
          {fileError && (
            <p className="mt-3 flex items-center gap-1.5 text-xs text-rose-600">
              <AlertCircle className="h-4 w-4" /> {fileError}
            </p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader><CardTitle>Target role</CardTitle></CardHeader>
        <CardContent className="space-y-5">
          <Field label="Job title" htmlFor="jobTitle" hint="Optional, e.g. Senior Backend Engineer">
            <Input
              id="jobTitle"
              value={jobTitle}
              onChange={(e) => setJobTitle(e.target.value)}
              placeholder="Senior Backend Engineer"
            />
          </Field>
          <Field label="Job description" htmlFor="jobDescription" hint="Optional, but recommended for skill and semantic matching">
            <Textarea
              id="jobDescription"
              value={jobDescription}
              onChange={(e) => setJobDescription(e.target.value)}
              placeholder="Paste the job description here…"
              rows={8}
            />
          </Field>
        </CardContent>
      </Card>

      {error && (
        <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" /> <span>{error}</span>
        </div>
      )}

      <div className="flex items-center justify-end gap-3">
        {result && !analyzing && (
          <Button variant="secondary" onClick={() => navigate('results')}>View last results</Button>
        )}
        <Button variant="ghost" onClick={() => { clearFile(); setJobTitle(''); setJobDescription(''); }} disabled={analyzing}>
          Reset
        </Button>
        <Button icon={Sparkles} loading={analyzing} onClick={submit} size="lg">
          {analyzing ? 'Analyzing…' : 'Analyze resume'}
        </Button>
      </div>
    </div>
  );
}