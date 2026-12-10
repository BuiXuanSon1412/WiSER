# WiSER

Sequential change-point detection under weak-moment conditions. Research implementation
of `main.tex`. So far the mathematical core and the three detectors exist; see `docs/progress.md`.

## Install and test

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
.venv/bin/ruff check src tests
.venv/bin/mypy
```
