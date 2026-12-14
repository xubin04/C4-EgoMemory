# Collaboration Guide

## Branches

- `main`: stable integration branch; do not develop directly on it.
- `feature/b-memory`: B module memory construction and schema changes.
- `feature/d-demo`: D module UI/demo/integration changes.
- `feature/ac-*`: A+C fixes and experiments.

## Workflow

```bash
git switch main
git pull --ff-only origin main
git switch -c feature/<short-name>
# edit and test
python -m pytest -q
git add <specific-files>
git commit -m "feat: describe the change"
git push -u origin feature/<short-name>
```

Then open a Pull Request into `main`. At least one teammate should review changes to:

- JSONL schemas;
- query-time cutoff logic;
- evaluation prompts or metrics;
- shared `ACService` interfaces.

Do not commit videos, API keys, cache directories, personal paths, or generated virtual
environments.

## Before requesting review

- [ ] `python -m pytest -q` passes.
- [ ] No query code reads `answer`, `target_time`, `reason`, or hidden labels.
- [ ] All evidence obeys the query-time cutoff.
- [ ] New result numbers come from committed scripts, not manual edits.
- [ ] Data-contract changes are documented in `docs/INTEGRATION_GUIDE.md`.

