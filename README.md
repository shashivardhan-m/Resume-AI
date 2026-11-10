# Resume Screening with TF-IDF and Cosine Similarity

A resume-ranking tool that scores each resume by how closely its text matches a job description. It uses TF-IDF vectors and cosine similarity, so it is a transparent baseline: there is no trained model, and no labelled hiring data was used.

## How it works

1. **Preprocessing:** lowercasing, removal of email addresses and phone numbers, tokenisation, stopword removal (including a few resume-specific stopwords) and WordNet lemmatisation.
2. **Vectorisation:** TF-IDF over the job description and all resumes together (unigrams and bigrams, up to 10,000 features).
3. **Scoring:** cosine similarity between the job description vector and each resume vector, giving a score between 0 and 1.
4. **Ranking:** resumes are sorted by score, with an optional minimum threshold and a list of matched key terms. Optional skill weights can boost chosen terms.

PDF resumes are supported through PyPDF2 and pdfplumber.

## Example

Running the pipeline on the bundled sample data (`data/job_description.txt` and the three files in `data/resumes/`):

| Rank | Resume | Similarity |
|---|---|---|
| 1 | resume1.txt | 0.261 |
| 2 | resume3.txt | 0.094 |
| 3 | resume2.txt | 0.054 |

The sample resumes and job description are synthetic. Scores are relative, so use them to compare candidates for the same role rather than as an absolute match percentage.

## Limitations

- **Keyword overlap, not understanding.** TF-IDF matching rewards shared vocabulary. It misses synonyms ("ML" vs "machine learning") and cannot judge seniority, context or quality.
- **Not evaluated against human judgement.** There is no labelled dataset in this project, so ranking quality has not been measured.
- **Limited anonymisation.** Emails and phone numbers are removed, but names and other personal details are not. This tool has not been audited for bias.
- Suitable as a learning project and a first-pass sorting aid. It should not be the only basis for hiring decisions.

## Setup

```bash
git clone https://github.com/shashivardhan-m/Resume-AI.git
cd Resume-AI
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## Usage

**Web app:**

```bash
streamlit run app/streamlit_app.py
```

The app lets you upload a job description and resumes (text or PDF), set a similarity threshold, and view ranked results and analytics.

**Python:**

```python
from src.main import ResumeScreeningSystem

system = ResumeScreeningSystem()
results = system.run_complete_pipeline(
    job_description="Python developer with machine learning experience",
    resumes=[
        "Experienced Python developer with 5 years ML background",
        "Java developer with web application experience",
        "Data scientist specializing in Python and deep learning",
    ],
    resume_names=["Candidate A", "Candidate B", "Candidate C"],
    threshold=0.0,
)

for c in results:
    print(c["rank"], c["name"], f"{c['match_percentage']:.1f}%")
```

To rank resumes from files, call `load_resumes_from_files(paths)`, then `preprocess_all_documents()`, `vectorize_documents()`, `calculate_similarities()` and `rank_candidates()` in order.

## Tests

```bash
python -m unittest discover -s tests
```

The tests cover preprocessing, vectorisation, similarity, ranking and an end-to-end run.

## Project structure

```
Resume-AI/
├── app/
│   └── streamlit_app.py     # Streamlit interface
├── data/
│   ├── job_description.txt  # Sample job description (synthetic)
│   └── resumes/             # Sample resumes (synthetic)
├── notebooks/
│   └── resume_screening_experiment.ipynb
├── src/
│   ├── main.py              # ResumeScreeningSystem pipeline
│   ├── preprocess.py        # Text cleaning
│   ├── vectorize.py         # TF-IDF
│   ├── similarity.py        # Cosine similarity and skill weighting
│   ├── ranker.py            # Ranking and thresholding
│   ├── pdf_parser.py        # PDF text extraction
│   └── utils.py
├── tests/
│   └── test_similarity.py
├── requirements.txt
└── LICENSE
```

## License

MIT. See [LICENSE](LICENSE).