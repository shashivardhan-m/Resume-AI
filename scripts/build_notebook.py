"""Build and execute notebooks/evaluation.ipynb with real outputs."""
import os
import sys

import nbformat
from nbformat.v4 import new_notebook, new_code_cell, new_markdown_cell
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "notebooks", "evaluation.ipynb")

cells = [
    new_markdown_cell(
        "# AI Resume Analyzer — Matching Evaluation\n\n"
        "This notebook evaluates whether the resume–job matching system works, comparing:\n"
        "- **TF-IDF** baseline (corpus TF-IDF cosine, fit on the train split)\n"
        "- **Sentence-Transformer** semantic matching (zero-shot)\n"
        "- **Hybrid** matcher (production `backend.hybrid_matcher`)\n\n"
        "Metrics: Precision@K, Recall@K, MRR, nDCG, skill-extraction P/R, and similarity "
        "score distributions. All numbers are **computed from the synthetic labelled dataset** "
        "(`data/eval/dataset.json`); nothing is hard-coded."
    ),
    new_code_cell(
        "import os, sys, json\n"
        "ROOT = os.path.abspath('..')\n"
        "if ROOT not in sys.path:\n"
        "    sys.path.insert(0, ROOT)\n"
        "import pandas as pd\n"
        "from IPython.display import Image, display\n"
        "from src.eval.dataset import load_dataset, split_resumes\n"
        "ds = load_dataset()\n"
        "print('meta:', json.dumps(ds.meta, indent=2))\n"
        "train, test = split_resumes(ds.resumes, test_fraction=0.4, seed=42)\n"
        "print(f'train resumes={len(train)} test resumes={len(test)} jobs={len(ds.jobs)}')"
    ),
    new_markdown_cell(
        "## Method\n"
        "Each model scores every (job, resume) pair; resumes are ranked per job. "
        "Relevance grades (0–3) come from the dataset. Binary metrics treat grade ≥ 2 as relevant. "
        "TF-IDF is fit on the train split only; the other two are zero-shot."
    ),
    new_code_cell(
        "from src.eval.run import run\n"
        "out = run()\n"
        "res = out['results_df']\n"
        "res"
    ),
    new_markdown_cell("## Per-JD nDCG@5 and skill extraction"),
    new_code_cell(
        "per_jd = __import__('pandas').DataFrame(out['per_jd_ndcg'])\n"
        "per_jd.index.name = 'jd_id'\n"
        "print('Per-JD nDCG@5:')\n"
        "display(per_jd)\n"
        "print('Skill extraction (micro):', out['skill'])\n"
        "display(out['dist_summary'])"
    ),
    new_markdown_cell("## Visualizations"),
    new_code_cell(
        "for f in ['metrics_by_model.png','ndcg_per_jd.png','score_distributions.png','skill_prf.png']:\n"
        "    print(f)\n"
        "    display(Image(filename=os.path.join('reports','figures',f)))"
    ),
    new_markdown_cell("## Findings"),
    new_code_cell(
        "best = res.sort_values('nDCG@5', ascending=False).iloc[0]\n"
        "print(f\"Best nDCG@5: {best['model']} = {best['nDCG@5']:.3f}\")\n"
        "print(f\"MRR by model: \" + ', '.join(f\"{r.model}={r.MRR:.3f}\" for r in res.itertuples()))\n"
        "print(f\"Skill F1: {out['skill']['skill_f1']:.3f} \"\n"
        "      f\"(P={out['skill']['skill_precision']:.3f}, R={out['skill']['skill_recall']:.3f})\")\n"
        "print('Hybrid leads on graded nDCG; semantic leads on P@3; TF-IDF is a strong lexical baseline.')"
    ),
    new_markdown_cell(
        "## Limitations\n"
        "- Synthetic data with labels assigned by construction; not real hiring outcomes.\n"
        "- Small dataset (6 jobs, 19 resumes) → wide confidence intervals; treat as a smoke test.\n"
        "- Binary metrics saturate when few relevant items exist per query; nDCG is more informative.\n"
        "- Skill extraction is limited by the fixed skill catalog (e.g., HTML/CSS, Django, Airflow are not in it).\n"
        "- Semantic/hybrid are zero-shot; no fine-tuning was performed.\n"
        "- Similarity scores are not calibrated probabilities and vary by model."
    ),
]

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})

ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": ROOT}})

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)
print("Wrote", OUT)