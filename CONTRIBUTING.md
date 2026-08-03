# Contributing

Contributions that improve correctness, reproducibility, documentation, or portability are welcome.

## Development setup

Create the supported environment and install the project in editable mode:

```bash
conda env create -f env.yaml
conda activate reactot
pip install -e ".[test]" --no-deps
```

## Changes

- Keep Python code compatible with Python 3.10, use four-space indentation, and keep lines at or below 119 characters.
- Preserve explicit experiment switches and deterministic seed handling.
- Add focused CPU-only tests under `tests/` when changing core logic.
- Do not commit Transition1x data, model weights, W&B credentials, logs, or machine-specific paths.
- For model changes, report the training seed, checkpoint provenance, evaluation solver, NFE, and before/after metrics.

Run the available checks before opening a pull request:

```bash
pytest -q
flake8 reactot tests
```

Flake8 is optional in the base environment. Pull requests should explain the scientific or engineering motivation,
list validation commands, and state any data or hardware assumptions.
