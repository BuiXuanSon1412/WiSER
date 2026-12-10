# Progress

## Current status
Stages 1–3 complete (2026-12-10). Stage 4 not started.

## Stage 3 completion
- `core/polygon.py`, `methods/ons.py`, `methods/wiser_online.py`.
- Update ordering, predictability, undiscounted statistic, feasibility and positive
  curvature are tested. All tests pass; ruff and mypy clean.
- **Open, blocks a meaningful Tier 1:** I-25 (manuscript constants do not learn at
  practical sizes).

## Stage 2 completion
- `quadrature/` (grid and boundary-fitted rules, diagnostics), `methods/` (batched detector
  interface, mixture detector), `scripts/quadrature_convergence.py`.
- Recursion agrees with direct summation; Unif and Edge share one detector; resolution
  sensitivity measured (notes §G). Open: I-24 (which rule to use in experiments).

## Stage 1 completion
- `pyproject.toml`, `.gitignore`, local `.venv`.
- `src/wiser/core/`: `parameters.py`, `dual.py`, `region.py`, `information.py`.
- Tests: 63 passed, 0 failed (about 3 minutes); ruff and mypy clean.
- Acceptance: feasibility checked against an independent optimiser; the information
  estimator reports error, convergence and distance to the boundary.
- Limits: slow information estimator and projection (notes §F).

## Stage 0 completion report (2026-12-10)

### Audit
- Branch `main`, commits `e32dfca`, `470154c`. Tracked: `README.md` (title only).
- Untracked at audit time: `IMPLEMENTATION_PLAN.md`, `main.tex`.
- No source, tests, configs, data, outputs, `.gitignore`, packaging or `.bib`. Nothing to reuse.
- Python 3.11.2. PyYAML present; numpy, scipy, pandas, matplotlib, pytest absent.
- LaTeX not found on PATH.

### Roadmap comparison

| Stage | Status |
|---|---|
| 0 audit and specification | done |
| 1 mathematical core | done |
| 2 mixture detector | done |
| 3 WiSER-Online | done (I-2, I-25 open) |
| 4 simulation | not started (I-15, I-16 open) |
| 5 evaluation and baselines | not started (I-18–I-21 open) |
| 6–8 experiments | not started |
| 9 documentation | not started |

### Acceptance criteria
- Components mapped to equations/pseudocode: yes (`method_specification.md` §9).
- Approximations and open decisions recorded: yes (`implementation_notes.md`).
- No existing files overwritten: yes (only new files in `docs/`).

### Tests
No test suite yet. A throwaway standard-library check (not kept in the repository) compared
`Φ` with a grid minimum at three points (agreement to about 1e−9) and checked I-5, I-6 and
the schedule values.

## Next tasks

1. **Stages 4–5:** simulation, metrics, baselines. Survival pilot before Tier 1 (I-4).
2. **Stages 6–8:** Tier 1, Tier 2, Tier 3. Then Stage 9.

Needed from the author: I-24 and I-25 before Stage 6; I-2/I-3 before any theoretical claim about the
online detector's delay; I-15–I-21 before Stages 4–8.
