# C4-EgoMemory Data Readiness & Audit Summary

Summary of audited metrics from [`results/data_audit/dataset_metrics.json`](../results/data_audit/dataset_metrics.json) and [`results/groundvqa/data_audit/dataset_audit.json`](../results/groundvqa/data_audit/dataset_audit.json).

---

## 1. GroundVQA-C4 Splits (`data_qaEgo4D/`)

- **Dev (`data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json`)**:
  - `3` videos, `20` questions, `0.3355` video hours, `41` native `30 s` clips (`0` duration mismatches `> 0.2 s`).
  - Mean evidence span `9.7 s` (`min = 1.0 s`, `max = 41.0 s`); `8/20` questions have evidence `<= 2 s`, `13/20 <= 5 s`, and `6/20` cross a 30-second clip boundary.
  - Answer distribution: `A=1`, `B=6`, `C=8`, `D=5`.
- **Test (`data_qaEgo4D/test/groundvqa-c4-short-test-150.json`)**:
  - Audited snapshot (`dataset_audit.json`) recorded `25` videos, `149` questions, `3.2526` video hours, `392` native clips (`43/149 <= 2 s`, `74/149 <= 5 s`, `38/149` cross 30s boundaries).
  - *Note*: The latest teammate update committed `150` questions in `data_qaEgo4D/test/groundvqa-c4-short-test-150.json` (verified in `tests/test_datasets.py`), keeping labels completely untouched and excluded from inference.

![GroundVQA Data Audit Overview](../results/groundvqa/data_audit/dataset_quality_overview.png)

---

## 2. EgoLife Clip Bank Readiness (`vedio_test_20` Sample Audit)

Source: [`results/data_audit/dataset_metrics.json`](../results/data_audit/dataset_metrics.json).

- `137` native clips (`4,097.6 s` total at `20 fps`, `1408x1408`), `1` gap `> 0.2 s` (`max 0.32 s`), `0` overlaps.
- `5,980` subtitle cues (`3,860` overlapping video duration; `2,120` outside clip bounds).
- Visual quality flags: `1` dark clip, `0` overexposed, `0` blurred (median brightness `52.14`, blur variance `201.12`).
- Audio streams on GroundVQA: only a subset of MP4 containers carry an audio track, so silent clips are marked explicitly rather than fabricating transcripts.

![EgoMemory Data Readiness Overview](../results/data_audit/data_readiness_overview.png)
