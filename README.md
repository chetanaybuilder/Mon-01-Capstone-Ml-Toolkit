# ML Toolkit

A focused Python toolkit for implementing, testing, and demonstrating machine learning algorithms.

## Project structure

```text
ml-toolkit/
├── src/ml_toolkit/
│   ├── optimizers/
│   ├── decomposition/
│   ├── naive_bayes/
│   └── utils/
├── tests/
├── examples/
├── pyproject.toml
└── requirements.txt
```

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

## Running tests

```powershell
python -m pytest
```
