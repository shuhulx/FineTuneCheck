# Contributing to FineTuneCheck

For a change to a metric or judge, include a small independently calculated example and specify which observations should be excluded. For a new probe, document its source, permission to redistribute, scoring rule and intended evaluation population.

## Development Setup

```bash
git clone https://github.com/shuhulx/finetunecheck.git
cd finetunecheck
pip install -e ".[dev,deep,mcp]"
python -m pip install pre-commit
pre-commit install
```

## Running Tests

```bash
make test        # run the test suite
make lint        # run Ruff
make format      # format the code
make ci          # run the local lint and test checks
```

## Pull Requests

1. Fork the repository and create a branch.
2. Make one focused change.
3. Add or update tests when behavior changes.
4. Run `make ci`.
5. Open a pull request and explain the problem your change solves.

For a large change, open an issue first so we can agree on the direction before you spend a lot
of time on it.
