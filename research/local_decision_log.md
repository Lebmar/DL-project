# Local decision log (2026-12-05)

## Source of truth
- GitHub repo `Lebmar/DL-project` main, shallow clone at `03_code/DL-project`. Upstream commit `b0b7317` (2026-10-11) is the baseline evidence set.
- Local `DSAA2012_Proposal_Chengxuan_YUAN_50025581.pdf` appendix claims a three-dataset × five-paired-seed × two-architecture × 128-path replication. No corresponding code, data, seeds, manifests, or outputs exist locally or in the repository.

## Decisions confirmed with the student
1. Treat the appendix replication as **not yet performed**. No result in the final report may rely on it. All numbers must come from artifacts produced in this local working session, with run manifests and hashes.
2. Use `03_code/DL-project` as the single code base. Do not overwrite the course skeleton folders or the two proposal PDFs.
3. Research freeze time is **not yet fixed**. The 12/8 18:00 checkpoint was proposed as internal risk control, not a course rule. Only the course deadline (2026-12-11 23:59 for report and video) is hard. Final freeze date will be set after the mechanism results are in; recommendation is no later than 12/9.

## Environment
- Python 3.12.13 via uv, virtualenv `03_code/DL-project/.venv`.
- Installed from `requirements-lock.txt`: torch 2.14.1, numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, matplotlib 3.11.2.
- No HPC used; all pilots are CPU-only.
