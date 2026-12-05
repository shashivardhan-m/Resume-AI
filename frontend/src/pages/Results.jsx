import React from 'react';
import {
  ArrowRight, Brain, CheckCircle2, Download, FileText, Gauge, Lightbulb, Sparkles, Target, XCircle,
} from 'lucide-react';
import { useApp } from '../state/AppContext';
import {
  Badge, Button, Card, CardContent, CardHeader, CardTitle, Chip, EmptyState,
  ScoreRing, SectionHeading,
} from '../components/ui';
import ProvenanceBadge from '../components/explain/ProvenanceBadge';
import ScoreBreakdown from '../components/explain/ScoreBreakdown';
import SkillMatchMatrix from '../components/explain/SkillMatchMatrix';
import MissingSkillsPanel from '../components/explain/MissingSkillsPanel';
import RecommendationCard from '../components/explain/RecommendationCard';
import { downloadReport } from '../lib/api';

export default function Results() {
  const { result, navigate, settings, pushToast } = useApp();

  if (!result) {
    return (
      <EmptyState
        icon={FileText}
        title="No analysis to show"
        description="Upload a resume and run an analysis to see the full breakdown."
        action={<Button icon={Sparkles} onClick={() => navigate('analyze')}>New analysis</Button>}
      />
    );
  }

  const sections = result.section_scores || {};
  const quality = sections.impact_and_metrics != null && sections.structure_and_formatting != null
    ? Math.round((sections.impact_and_metrics + sections.structure_and_formatting) / 2)
    : null;

  const gaps = result.skill_gaps || {};
  const matched = gaps.matched_skills || [];
  const missing = gaps.missing_skills || [];
  const recommended = gaps.recommended_skills || [];

  const overallSource = result.demo_mode ? 'demo_heuristic' : 'llm_judgment';
  const sectionSource = result.demo_mode ? 'demo_heuristic' : 'llm_judgment';
  const measuredBreakdown = result.hybrid_score_breakdown || [];
  const hybridProv = result.hybrid_score_provenance || {};
  const measuredOverallSource = hybridProv.overall_job_match === 'measured' ? 'measured' : overallSource;
  const measuredOverall = measuredBreakdown.length
    ? measuredBreakdown.reduce((a, b) => a + (b.contribution || 0), 0)
    : null;
  const skillMatches = result.skill_matches || [];
  const semanticMatches = result.semantic_matches || [];
  const missingDetail = result.missing_skills_detail || [];
  const rewrites = result.bullet_rewrites || [];
  const [pdfBusy, setPdfBusy] = React.useState(false);

  const onDownloadPdf = async () => {
    if (!result.id) return;
    setPdfBusy(true);
    try {
      const blob = await downloadReport(result.id);
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `resume-report-${result.id}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      pushToast('Report downloaded.', 'success');
    } catch (e) {
      pushToast(e.message || 'Could not generate report.', 'error');
    } finally {
      setPdfBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Demo banner */}
      {result.demo_mode && settings.showDemoBanner && (
        <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-4 text-sm text-amber-800">
          <Lightbulb className="mt-0.5 h-4 w-4 shrink-0" />
          <span><strong>Demo mode.</strong> This is a heuristic preview, not a live AI analysis. Configure <code>GEMINI_API_KEY</code> for full results.</span>
        </div>
      )}

      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent-50">
            <FileText className="h-5 w-5 text-accent-600" />
          </div>
          <div>
            <h2 className="text-lg font-semibold text-slate-900">{result.file_name}</h2>
            <p className="text-xs text-slate-400">
              {result.demo_mode ? 'Demo analysis' : 'Live AI analysis'}{result.created_at ? ` · ${result.created_at}` : ''}
            </p>
          </div>
        </div>
        <Button variant="secondary" icon={ArrowRight} onClick={() => navigate('improvement')}>Improve resume</Button>
        {result.id && (
          <Button variant="dark" icon={Download} loading={pdfBusy} onClick={onDownloadPdf}>Download PDF</Button>
        )}
      </div>

      {/* Score overview */}
      <div className="grid gap-4 lg:grid-cols-4">
        <Card className="flex flex-col items-center justify-center p-6">
          <ScoreRing value={result.overall_score} label="Job match" />
          <p className="mt-2 text-center text-xs text-slate-400">Overall job-suitability</p>
          <div className="mt-2"><ProvenanceBadge source={overallSource} /></div>
        </Card>
        <Card className="flex flex-col justify-center p-5">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-400"><Gauge className="h-4 w-4" /> ATS keyword</div>
          <div className="mt-2 text-3xl font-bold text-slate-900">{result.ats_score == null ? '—' : `${Math.round(result.ats_score)}%`}</div>
          <p className="mt-1 text-xs text-slate-400">TF-IDF cosine overlap</p>
        </Card>
        <Card className="flex flex-col justify-center p-5">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-400"><Brain className="h-4 w-4" /> Semantic</div>
          <div className="mt-2 text-3xl font-bold text-slate-900">{result.semantic_match == null ? '—' : `${Math.round(result.semantic_match)}%`}</div>
          <p className="mt-1 text-xs text-slate-400">{result.semantic_match == null ? 'No JD or model' : (result.semantic_model || 'section-level')}</p>
        </Card>
        {result.semantic_whole_doc != null && (
          <Card className="flex flex-col justify-center p-5">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-400"><Target className="h-4 w-4" /> Semantic (whole doc)</div>
            <div className="mt-2 text-3xl font-bold text-slate-900">{Math.round(result.semantic_whole_doc)}%</div>
            <p className="mt-1 text-xs text-slate-400">Embedding vs full resume body</p>
          </Card>
        )}
        <Card className="flex flex-col justify-center p-5">
          <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-400"><Target className="h-4 w-4" /> Resume quality</div>
          <div className="mt-2 text-3xl font-bold text-slate-900">{quality == null ? '—' : quality}</div>
          <p className="mt-1 text-xs text-slate-400">Heuristic from section scores</p>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Score breakdown (measured + LLM, clearly separated) */}
        <Card className="lg:col-span-2">
          <CardHeader><CardTitle>Score breakdown</CardTitle></CardHeader>
          <CardContent>
            <ScoreBreakdown
              overall={measuredOverall != null ? measuredOverall : result.overall_score}
              overallSource={measuredOverall != null ? measuredOverallSource : overallSource}
              breakdown={measuredBreakdown}
              breakdownNote={hybridProv.note}
              sectionScores={sections}
              sectionSource={sectionSource}
            />
            {result.scoring_method && (
              <p className="mt-3 text-[11px] text-slate-400">Scoring method: {result.scoring_method}</p>
            )}
          </CardContent>
        </Card>

        {/* Recruiter summary */}
        <Card>
          <CardHeader><CardTitle>Recruiter summary</CardTitle></CardHeader>
          <CardContent>
            <p className="text-sm leading-relaxed text-slate-600">{result.summary || 'No summary returned.'}</p>
            {result.key_strengths?.length > 0 && (
              <div className="mt-4 space-y-2">
                {result.key_strengths.map((s, i) => (
                  <div key={i} className="flex items-start gap-2 text-sm text-slate-600">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-500" /> <span>{s}</span>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      {/* Skills */}
      <Card>
        <CardHeader><CardTitle>Skill matching</CardTitle></CardHeader>
        <CardContent className="space-y-5">
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">Matched ({matched.length})</p>
            <div className="flex flex-wrap gap-2">
              {matched.length ? matched.map((s) => <Chip key={s} tone="emerald">{s}</Chip>) : <span className="text-sm text-slate-400">No matched skills returned.</span>}
            </div>
          </div>
          <div>
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">Missing ({missing.length})</p>
            <div className="flex flex-wrap gap-2">
              {missing.length ? missing.map((s) => <Chip key={s} tone="rose">{s}</Chip>) : <span className="text-sm text-slate-400">No missing skills identified.</span>}
            </div>
          </div>
          {recommended.length > 0 && (
            <div>
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">Recommended</p>
              <div className="flex flex-wrap gap-2">
                {recommended.map((s) => <Chip key={s} tone="accent">{s}</Chip>)}
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Skill match evidence */}
      {(skillMatches.length > 0 || semanticMatches.length > 0) && (
        <Card>
          <CardHeader><CardTitle>Skill match evidence</CardTitle></CardHeader>
          <CardContent>
            <p className="mb-3 text-xs text-slate-400">
              Exact = skill name appears in both resume and JD. Semantic = embedding similarity above threshold, not an exact name match.
            </p>
            <SkillMatchMatrix matches={skillMatches} semanticMatches={semanticMatches} />
          </CardContent>
        </Card>
      )}

      {/* Missing skills with rationale + false-positive toggle */}
      {missingDetail.length > 0 && (
        <Card>
          <CardHeader><CardTitle>Missing skills — why flagged</CardTitle></CardHeader>
          <CardContent>
            <p className="mb-3 text-xs text-slate-400">
              A missing skill is not proof you lack it. Mark any that are incorrect to keep them out of your review.
            </p>
            <MissingSkillsPanel items={missingDetail} analysisId={result.id} />
          </CardContent>
        </Card>
      )}

      {/* Rewrite recommendations */}
      {rewrites.length > 0 && (
        <Card>
          <CardHeader><CardTitle>Bullet recommendations</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            {rewrites.map((b, i) => <RecommendationCard key={i} bullet={b} />)}
          </CardContent>
        </Card>
      )}

      {/* Requirement-level (from hybrid) */}
      {result.hybrid_requirements?.length > 0 && (
        <Card>
          <CardHeader><CardTitle>Requirement-level match</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            {result.hybrid_requirements.map((r, i) => (
              <div key={i} className="rounded-xl border border-slate-100 p-3">
                <div className="flex items-center justify-between gap-3">
                  <p className="text-sm text-slate-700">{r.requirement}</p>
                  <Badge tone={r.requirement_score >= 60 ? 'emerald' : r.requirement_score >= 30 ? 'amber' : 'rose'}>{r.requirement_score}/100</Badge>
                </div>
                {r.skills_matched?.length > 0 && (
                  <p className="mt-1 flex items-center gap-1 text-xs text-emerald-600"><CheckCircle2 className="h-3.5 w-3.5" /> {r.skills_matched.join(', ')}</p>
                )}
                {r.skills_required?.filter((s) => !r.skills_matched?.includes(s)).length > 0 && (
                  <p className="mt-1 flex items-center gap-1 text-xs text-rose-500"><XCircle className="h-3.5 w-3.5" /> Missing: {r.skills_required.filter((s) => !r.skills_matched?.includes(s)).join(', ')}</p>
                )}
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      {result.prompt_injection_detected && (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
          Note: possible prompt-injection phrasing was detected in the input and ignored by the analyzer.
        </div>
      )}

      <div className="flex justify-end">
        <Button size="lg" icon={ArrowRight} onClick={() => navigate('improvement')}>Review bullet improvements</Button>
      </div>
    </div>
  );
}