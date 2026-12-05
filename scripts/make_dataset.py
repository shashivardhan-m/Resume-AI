"""
Generate a synthetic, fully-labelled evaluation dataset for resume-job matching.

The dataset is *synthetic* and the relevance grades are assigned by construction
(explicit, documented rules) -- they are ground-truth labels, not model output.
Running this script is deterministic (fixed ordering, no randomness) so the
committed ``data/eval/dataset.json`` is reproducible.

Usage:
    python3 scripts/make_dataset.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "data", "eval", "dataset.json"))

# ---------------------------------------------------------------------------
# Job descriptions (queries). required_skills is the ground-truth skill set.
# ---------------------------------------------------------------------------
JOBS = [
    {
        "id": "jd_backend",
        "title": "Senior Backend Engineer",
        "text": (
            "We are hiring a Senior Backend Engineer to design scalable APIs and microservices. "
            "Requirements: strong Python, PostgreSQL, Redis, Docker, Kubernetes, AWS, REST API, "
            "system design, and CI/CD. Experience with distributed systems required."
        ),
        "required_skills": ["python", "postgresql", "redis", "docker", "kubernetes", "aws", "rest api", "system design", "ci/cd"],
    },
    {
        "id": "jd_frontend",
        "title": "Frontend Engineer (React)",
        "text": (
            "Build accessible, high-performance web interfaces. Requirements: JavaScript, TypeScript, "
            "React, HTML/CSS, REST API, GraphQL, unit testing with Jest, and Git. Experience with "
            "design systems and web accessibility a plus."
        ),
        "required_skills": ["javascript", "typescript", "react", "rest api", "graphql", "testing", "git"],
    },
    {
        "id": "jd_ml",
        "title": "Machine Learning Engineer",
        "text": (
            "Own the ML lifecycle from data to production. Requirements: Python, machine learning, "
            "deep learning, PyTorch, TensorFlow, pandas, data science, NLP, Docker, and AWS. "
            "Experience with model deployment and distributed training preferred."
        ),
        "required_skills": ["python", "machine learning", "deep learning", "pytorch", "tensorflow", "pandas", "data science", "nlp", "docker", "aws"],
    },
    {
        "id": "jd_devops",
        "title": "Platform / DevOps Engineer",
        "text": (
            "Automate infrastructure and delivery. Requirements: Linux, Bash, Docker, Kubernetes, "
            "Terraform, Ansible, AWS, CI/CD, Redis, and system design. Strong troubleshooting and "
            "observability skills required."
        ),
        "required_skills": ["linux", "bash", "docker", "kubernetes", "terraform", "ansible", "aws", "ci/cd", "redis", "system design"],
    },
    {
        "id": "jd_fullstack",
        "title": "Full-Stack Engineer",
        "text": (
            "Ship end-to-end features across the stack. Requirements: JavaScript, TypeScript, React, "
            "Node.js, Python, PostgreSQL, Docker, REST API, Git, and unit testing. Experience with "
            "AWS and microservices preferred."
        ),
        "required_skills": ["javascript", "typescript", "react", "node.js", "python", "postgresql", "docker", "rest api", "git", "testing", "aws", "microservices"],
    },
    {
        "id": "jd_data",
        "title": "Data Engineer",
        "text": (
            "Build reliable data pipelines and warehouses. Requirements: Python, SQL, PostgreSQL, "
            "Spark, Kafka, Airflow, AWS, Docker, data science, and data modeling. Experience with "
            "streaming and batch processing required."
        ),
        "required_skills": ["python", "sql", "postgresql", "spark", "kafka", "aws", "docker", "data science"],
    },
]

# ---------------------------------------------------------------------------
# Resumes. ``skills`` is the ground-truth skill set for skill-extraction eval.
# profile is used only for stratified train/test splitting and documentation.
# ---------------------------------------------------------------------------
RESUMES = [
    # ---- Strong matches (grade 3 for their domain) ----
    {"id": "r_backend_strong", "profile": "strong", "domain": "backend",
     "skills": ["python", "postgresql", "redis", "docker", "kubernetes", "aws", "rest api", "system design", "ci/cd", "git"],
     "text": "Senior backend engineer with 8 years building Python microservices on AWS. Designed REST APIs, "
             "PostgreSQL schemas, Redis caching, Docker and Kubernetes deployments, and CI/CD pipelines."},
    {"id": "r_frontend_strong", "profile": "strong", "domain": "frontend",
     "skills": ["javascript", "typescript", "react", "rest api", "graphql", "testing", "git", "html", "css"],
     "text": "Frontend engineer expert in React and TypeScript. Built accessible design systems, consumed REST "
             "and GraphQL APIs, and wrote Jest unit tests. Strong Git and HTML/CSS fundamentals."},
    {"id": "r_ml_strong", "profile": "strong", "domain": "ml",
     "skills": ["python", "machine learning", "deep learning", "pytorch", "tensorflow", "pandas", "data science", "nlp", "docker", "aws"],
     "text": "Machine learning engineer shipping deep learning models with PyTorch and TensorFlow. Strong Python, "
             "pandas, data science and NLP. Deployed models in Docker on AWS."},
    {"id": "r_devops_strong", "profile": "strong", "domain": "devops",
     "skills": ["linux", "bash", "docker", "kubernetes", "terraform", "ansible", "aws", "ci/cd", "redis", "system design"],
     "text": "Platform engineer automating Linux fleets with Bash, Ansible, Terraform and Kubernetes. Deep AWS, "
             "Docker, Redis, CI/CD and distributed systems troubleshooting experience."},
    {"id": "r_data_strong", "profile": "strong", "domain": "data",
     "skills": ["python", "sql", "postgresql", "spark", "kafka", "aws", "docker", "data science"],
     "text": "Data engineer building Spark and Kafka pipelines with Python and SQL on AWS. Strong PostgreSQL "
             "modeling, Docker packaging and data science collaboration."},
    # ---- Partial matches (grade 2 for their domain) ----
    {"id": "r_backend_partial", "profile": "partial", "domain": "backend",
     "skills": ["python", "postgresql", "docker", "rest api", "git"],
     "text": "Backend developer with 3 years of Python and PostgreSQL. Built REST APIs and Docker images. "
             "Learning Kubernetes and AWS; limited Redis exposure."},
    {"id": "r_frontend_partial", "profile": "partial", "domain": "frontend",
     "skills": ["javascript", "react", "rest api", "git", "html", "css"],
     "text": "Web developer using JavaScript and React. Comfortable with REST APIs, Git, HTML and CSS. "
             "Limited TypeScript, GraphQL and testing experience."},
    {"id": "r_ml_partial", "profile": "partial", "domain": "ml",
     "skills": ["python", "machine learning", "pandas", "data science", "sql"],
     "text": "Data scientist with Python, pandas and machine learning. Some statistics and data science work. "
             "Limited deep learning, PyTorch and production deployment."},
    {"id": "r_devops_partial", "profile": "partial", "domain": "devops",
     "skills": ["linux", "bash", "docker", "aws", "git"],
     "text": "Systems administrator with Linux, Bash, Docker and AWS basics. Some CI exposure. "
             "Limited Kubernetes, Terraform and Ansible."},
    {"id": "r_data_partial", "profile": "partial", "domain": "data",
     "skills": ["python", "sql", "postgresql", "pandas", "aws"],
     "text": "Analytics engineer with Python, SQL and PostgreSQL. Some pandas and AWS. "
             "Limited Spark, Kafka and streaming experience."},
    # ---- Weak matches (grade 1 for their domain) ----
    {"id": "r_backend_weak", "profile": "weak", "domain": "backend",
     "skills": ["python", "git"],
     "text": "Junior developer with a Python course project and Git basics. No professional backend, "
             "database or cloud experience yet."},
    {"id": "r_frontend_weak", "profile": "weak", "domain": "frontend",
     "skills": ["javascript", "html", "css"],
     "text": "Student who built small JavaScript and HTML/CSS pages. No React, TypeScript or testing experience."},
    {"id": "r_ml_weak", "profile": "weak", "domain": "ml",
     "skills": ["python", "pandas"],
     "text": "Analyst with Python and pandas for reports. Completed an online ML intro. No deep learning "
             "or production ML experience."},
    {"id": "r_devops_weak", "profile": "weak", "domain": "devops",
     "skills": ["linux", "git"],
     "text": "IT support with basic Linux and Git usage. No cloud, containers or automation experience."},
    {"id": "r_data_weak", "profile": "weak", "domain": "data",
     "skills": ["sql", "pandas"],
     "text": "Junior analyst with SQL and pandas coursework. No Spark, Kafka or production data pipelines."},
    # ---- Hard negatives: lexically/semantically close but wrong (grade 0) ----
    {"id": "r_hardneg_backend", "profile": "hardneg", "domain": "frontend",
     "skills": ["javascript", "react", "node.js", "graphql", "testing"],
     "text": "Frontend and Node.js engineer. Mentions 'API', 'Docker' and 'AWS' in passing, but has never "
             "built backend services, PostgreSQL schemas or Kubernetes. Strong React/GraphQL profile."},
    {"id": "r_hardneg_frontend", "profile": "hardneg", "domain": "backend",
     "skills": ["python", "postgresql", "django", "rest api", "docker"],
     "text": "Backend Python engineer using Django and PostgreSQL. Mentions 'React' and 'TypeScript' only as "
             "technologies the team uses; no frontend, CSS or GraphQL work."},
    {"id": "r_hardneg_ml", "profile": "hardneg", "domain": "data",
     "skills": ["python", "sql", "spark", "kafka", "pandas", "aws"],
     "text": "Data engineer building Spark and Kafka pipelines in Python and SQL on AWS. Mentions 'machine "
             "learning' only as a downstream consumer; no model training, PyTorch or TensorFlow."},
    {"id": "r_hardneg_devops", "profile": "hardneg", "domain": "ml",
     "skills": ["python", "pytorch", "tensorflow", "machine learning", "deep learning", "aws"],
     "text": "ML engineer who uses Docker and AWS to run experiments. Mentions 'Kubernetes' and 'Terraform' "
             "only in a blog post; no infrastructure automation, Linux administration or Ansible."},
]

# ---------------------------------------------------------------------------
# Relevance grades by construction.
# grade 3 = strong, 2 = partial, 1 = weak, 0 = irrelevant / hard negative.
# A resume is graded against a JD when its domain matches the JD family; the
# four "hard negative" resumes are always 0 (they are close but wrong).
# ---------------------------------------------------------------------------
DOMAIN_TO_JD = {
    "backend": ["jd_backend", "jd_fullstack"],
    "frontend": ["jd_frontend", "jd_fullstack"],
    "ml": ["jd_ml"],
    "devops": ["jd_devops"],
    "data": ["jd_data"],
}
PROFILE_GRADE = {"strong": 3, "partial": 2, "weak": 1}


def build_relevance():
    pairs = []
    for jd in JOBS:
        for r in RESUMES:
            grade = 0
            if r["profile"] == "hardneg":
                grade = 0
            elif jd["id"] in DOMAIN_TO_JD.get(r["domain"], []):
                grade = PROFILE_GRADE[r["profile"]]
            else:
                # Off-domain but real skills -> weak cross-domain signal (grade 1)
                # only for strong profiles to avoid noise; else 0.
                grade = 1 if r["profile"] == "strong" else 0
            pairs.append({"jd_id": jd["id"], "resume_id": r["id"], "grade": grade})
    return pairs


def main():
    dataset = {
        "meta": {
            "name": "resume_ai_synthetic_eval",
            "version": "1.0.0",
            "description": (
                "Synthetic resume-job matching evaluation data. Relevance grades are assigned by "
                "construction (domain x profile), not by any model. Hard negatives are lexically/"
                "semantically close but wrong-domain resumes labelled 0."
            ),
            "grade_scale": {"3": "strong match", "2": "partial match", "1": "weak match", "0": "irrelevant/hard negative"},
            "n_jobs": len(JOBS),
            "n_resumes": len(RESUMES),
            "n_pairs": len(JOBS) * len(RESUMES),
        },
        "jobs": JOBS,
        "resumes": RESUMES,
        "relevance": build_relevance(),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print(f"Wrote {OUT} ({dataset['meta']['n_pairs']} labelled pairs)")


if __name__ == "__main__":
    main()