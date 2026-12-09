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

### Install from GitHub

```shell
git clone https://github.com/chetanaybuilder/Mon-01-Capstone-Ml-Toolkit.git
cd Mon-01-Capstone-Ml-Toolkit
python -m pip install .
```

### Install for development

From the repository directory, install in editable mode with the test dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

After installation, import the library as `ml_toolkit`:

```python
import ml_toolkit

print(ml_toolkit.__version__)
```

Once published on PyPI, install it with `python -m pip install ml_toolkit`.

## Running tests

```powershell
python -m pytest
```
