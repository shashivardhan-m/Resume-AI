import React, { useEffect, useState } from 'react';
import { Eye, FileText, History as HistoryIcon, Plus, Trash2 } from 'lucide-react';
import { useApp } from '../state/AppContext';
import { deleteAnalysis, getAnalysisDetail, getHistory } from '../lib/api';
import {
  Badge, Button, Card, EmptyState, ErrorState, IconButton, Modal, Skeleton,
} from '../components/ui';
import { formatDate } from '../lib/utils';

export default function History() {
  const { navigate, setResult, pushToast } = useApp();
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [pendingDelete, setPendingDelete] = useState(null);
  const [openingId, setOpeningId] = useState(null);

  const load = () => {
    setLoading(true);
    setError(null);
    getHistory()
      .then(setItems)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => { load(); }, []);

  const view = async (id) => {
    setOpeningId(id);
    try {
      const detail = await getAnalysisDetail(id);
      setResult(detail);
      navigate('results');
    } catch (e) {
      pushToast(e.message || 'Could not load analysis.', 'error');
    } finally {
      setOpeningId(null);
    }
  };

  const confirmDelete = async () => {
    if (!pendingDelete) return;
    try {
      await deleteAnalysis(pendingDelete);
      setItems((prev) => prev.filter((i) => i.id !== pendingDelete));
      pushToast('Analysis deleted.', 'success');
    } catch (e) {
      pushToast(e.message || 'Delete failed.', 'error');
    } finally {
      setPendingDelete(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-semibold text-slate-900">Analysis history</h2>
          <p className="mt-1 text-sm text-slate-500">Revisit, inspect, or delete past evaluations.</p>
        </div>
        <Button icon={Plus} onClick={() => navigate('analyze')}>New analysis</Button>
      </div>

      {loading ? (
        <div className="space-y-3">
          {[0, 1, 2, 3].map((i) => (
            <Card key={i} className="flex items-center gap-4 p-4">
              <Skeleton className="h-10 w-10 rounded-xl" />
              <div className="flex-1"><Skeleton className="h-4 w-48" /><Skeleton className="mt-2 h-3 w-32" /></div>
              <Skeleton className="h-8 w-16" />
            </Card>
          ))}
        </div>
      ) : error ? (
        <ErrorState description={error} onRetry={load} />
      ) : items.length === 0 ? (
        <EmptyState
          icon={HistoryIcon}
          title="No history yet"
          description="Your completed analyses will appear here."
          action={<Button size="sm" icon={Plus} onClick={() => navigate('analyze')}>New analysis</Button>}
        />
      ) : (
        <div className="space-y-3">
          {items.map((it) => (
            <Card key={it.id} className="flex flex-wrap items-center gap-4 p-4 transition-shadow hover:shadow-lift">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-accent-50">
                <FileText className="h-5 w-5 text-accent-600" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="truncate text-sm font-medium text-slate-800">{it.file_name}</p>
                  {it.job_title && <Badge tone="slate">{it.job_title}</Badge>}
                  {it.ats_score != null && <Badge tone="blue">ATS {Math.round(it.ats_score)}%</Badge>}
                </div>
                <p className="text-xs text-slate-400">{formatDate(it.created_at)}</p>
              </div>
              <div className="text-right">
                <div className="text-lg font-bold text-slate-900">{it.score ?? '—'}</div>
                <div className="text-[10px] uppercase text-slate-400">match</div>
              </div>
              <div className="flex gap-1">
                <IconButton icon={Eye} label="View details" onClick={() => view(it.id)} disabled={openingId === it.id} />
                <IconButton
                  icon={Trash2}
                  label="Delete"
                  onClick={() => setPendingDelete(it.id)}
                  className="hover:bg-rose-50 hover:text-rose-600"
                />
              </div>
            </Card>
          ))}
        </div>
      )}

      <Modal
        open={pendingDelete != null}
        onClose={() => setPendingDelete(null)}
        title="Delete analysis?"
        footer={
          <>
            <Button variant="ghost" onClick={() => setPendingDelete(null)}>Cancel</Button>
            <Button variant="danger" onClick={confirmDelete}>Delete</Button>
          </>
        }
      >
        <p className="text-sm text-slate-600">This permanently removes the analysis and its findings. This cannot be undone.</p>
      </Modal>
    </div>
  );
}