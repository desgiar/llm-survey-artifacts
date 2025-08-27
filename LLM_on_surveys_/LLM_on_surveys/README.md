# LLM Survey Artifacts — Exp1 & Exp2 Skeleton

This repository is a scaffold for experiments:
- **Exp1**: Persona-based simulation of SOC experts.
- **Exp2**: Distributional (aggregate) simulation.

## Structure
- `prompts/exp1/` and `prompts/exp2/` — prompt templates
- `configs/run.yaml` and `configs/run_exp2.yaml` — experiment configs
- `src/api/` — entrypoints (`main.py`, `main_exp2.py`)
- `src/models/` — add your model wrappers here (each must call `register("id", fn)`)
- `src/aggregation/`, `src/metrics/`, `src/reporting/` — analysis & reporting
- `scripts/run_all.sh`, `scripts/run_exp2.sh` — runners
- `env/requirements.txt` — dependencies

## Adding models
Create `src/models/<name>.py` with:

```python
from src.models import register
def my_model(prompt: str, **kw) -> str:
    return "text"
register("my_model", my_model)
```

List `"my_model"` in `configs/run.yaml` or `configs/run_exp2.yaml`.

## Running
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r env/requirements.txt
bash scripts/run_all.sh   # Exp1
bash scripts/run_exp2.sh  # Exp2
```
