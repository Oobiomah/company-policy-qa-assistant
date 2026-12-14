# Company Policy Q&A Assistant

A small REST API for answering employee questions using supplied company
policy documents, with policy-grounded responses and citations.

## Setup and run

**Setup instructions — placeholder:** Verify these commands in the target
environment after dependencies are approved and installed. This foundation
task does not install packages.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
python -m app.main
```

The service defaults to `127.0.0.1:8000`. Set `HOST` or `PORT` in the
environment or `.env` file to configure the bind address or port.

Set `GEMINI_API_KEY` in the untracked `.env` file before using `POST /ask`.
The model defaults to `gemini-3.5-flash-lite`; override it with `GEMINI_MODEL`.

## Tests

After installing the development dependencies, run:

```bash
python -m pytest
```

## Evaluation results

With the API running locally, collect responses for all 15 assessment
questions using:

```bash
python evaluation/run_evaluation.py
```

The runner writes `evaluation/results.csv` with the contract's required
columns. It leaves `outcome` blank and identifies collected rows awaiting
manual review; compare each answer and citation with the policy evidence
before assigning a permitted outcome. The runner does not grade answers. To
retry selected IDs while preserving all other existing rows, use:

```bash
python evaluation/run_evaluation.py --ids 1 14
```

Targeted retries require an existing `evaluation/results.csv` containing each
requested ID.

## Final evaluation summary

- Questions evaluated: 15
- Successful HTTP responses: 15/15
- Correct answers: 10
- Partially correct answers: 2
- Correct refusals: 3
- Incorrect answers: 0
- Wrong refusals: 0
- Missed refusals: 0

The two partially correct responses omitted policy qualifications rather than
giving incorrect figures: the learning budget applies only to permanent
employees, and the hotel-cost example requires qualification through the
Travel Desk under section 6 of the Business Travel Policy.

## Security

Keep credentials in environment variables or an untracked `.env` file. Never
commit secrets or add them to Git history.
