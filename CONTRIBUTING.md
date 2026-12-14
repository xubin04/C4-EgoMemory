# Collaboration Guide

## Branch & Workflow

All active development is integrated cleanly on `main`.

```bash
git pull --ff-only origin main
# edit and test
python -m pytest -q
git add <specific-files>
git commit -m "feat: describe the change"
git push origin main
```

Review carefully before pushing changes to:

- JSONL memory schemas (`src/egomemory/memory.py`);
- query-time cutoff logic (`is_complete_before`, `eligible`);
- evaluation prompts or metrics (`src/egomemory/vlm.py`, `src/egomemory/egolife.py`);
- shared `ACService` interfaces (`src/egomemory/service.py`).

Do not commit videos, API keys, cache directories, personal paths, or generated virtual environments.

## Verification Checklist

- [ ] `python -m pytest -q` passes.
- [ ] No query code reads `answer`, `target_time`, `reason`, or hidden labels.
- [ ] All evidence obeys the query-time cutoff.
- [ ] New result numbers come from committed scripts in `scripts/`, not manual edits.
- [ ] Pipeline usage is documented in [docs/RUNBOOK.md](docs/RUNBOOK.md).

