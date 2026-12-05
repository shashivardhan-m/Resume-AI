"""Dataset loading and deterministic, stratified train/test splitting."""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.abspath(os.path.join(HERE, "..", "..", "data", "eval", "dataset.json"))


@dataclass
class Dataset:
    jobs: List[dict]
    resumes: List[dict]
    relevance: Dict[Tuple[str, str], int]
    meta: dict

    def grade(self, jd_id: str, resume_id: str) -> int:
        return self.relevance.get((jd_id, resume_id), 0)


def load_dataset(path: str = DEFAULT_PATH) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rel = {(p["jd_id"], p["resume_id"]): int(p["grade"]) for p in raw["relevance"]}
    return Dataset(jobs=raw["jobs"], resumes=raw["resumes"], relevance=rel, meta=raw["meta"])


def split_resumes(resumes: List[dict], test_fraction: float = 0.4, seed: int = 42) -> Tuple[List[dict], List[dict]]:
    """
    Deterministic stratified split by ``profile`` so each profile appears in both
    splits. Uses a fixed seed and stable ordering for reproducibility.
    """
    import random

    rng = random.Random(seed)
    by_profile: Dict[str, List[dict]] = {}
    for r in resumes:
        by_profile.setdefault(r.get("profile", "na"), []).append(r)

    train, test = [], []
    for profile in sorted(by_profile):
        group = sorted(by_profile[profile], key=lambda x: x["id"])
        n_test = max(1, round(len(group) * test_fraction)) if len(group) > 1 else 0
        idx = list(range(len(group)))
        rng.shuffle(idx)
        test_idx = set(idx[:n_test])
        for i, r in enumerate(group):
            (test if i in test_idx else train).append(r)

    train.sort(key=lambda x: x["id"])
    test.sort(key=lambda x: x["id"])
    return train, test