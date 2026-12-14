# Company Policy Q&A Assistant

A small REST API for answering employee questions using supplied company
policy documents, with policy-grounded responses and citations.

## Setup and run

The project has been implemented and tested. The following commands install
the dependencies and start the API.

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

The initial evaluation collection process was performed with the API running
locally. To collect responses for all 15 assessment questions, use:

```bash
python evaluation/run_evaluation.py
```

The runner writes `evaluation/results.csv` with the contract's required
columns. During collection it leaves `outcome` blank and identifies collected
rows awaiting manual review; it does not grade answers. The collected answers
and citations were then manually graded against the policy evidence. The
committed `evaluation/results.csv` contains the completed evaluation, with
outcomes assigned for all 15 rows. To retry selected IDs while preserving all
other existing rows, use:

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
