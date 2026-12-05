# Contributing

Thanks for your interest in improving the AI Resume Analyzer.

## Getting started
1. Fork and clone the repo.
2. Copy `.env.example` to `.env` and configure it.
3. Install backend deps: `pip install -r requirements.txt`.
4. Install frontend deps: `cd frontend && npm install`.
5. Run tests: `PYTHONPATH=. python3 -m pytest -q`.
6. Build the frontend: `cd frontend && npm run build`.

## Development workflow
- Create a feature branch from `main`.
- Keep changes focused; add tests for new behavior.
- Run the full test suite and frontend build before opening a PR.
- Update docs (`README.md`, `EVALUATION.md`, `SECURITY.md`) when behavior changes.

## Code style
- Python: follow existing structure; type hints where practical; no secrets in code.
- Frontend: React + Tailwind; reuse `components/ui` primitives.
- Do not log resume contents or secrets.

## Security
- Never commit `.env`, keys, or candidate data.
- Report security issues privately (do not open a public issue with exploit details).

## Commit messages
Use clear, imperative subjects (e.g., `Add PDF report endpoint`).

## License
By contributing you agree your contributions are licensed under the MIT License.