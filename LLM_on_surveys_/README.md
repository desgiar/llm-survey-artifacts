# LLM Survey Artifacts

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r env/requirements.txt
```

### API keys (environment variables)
Set the providers you need:
```bash
export OPENAI_API_KEY="YOUR_KEY"
export GEMINI_API_KEY="YOUR_KEY"
export DEEPSEEK_API_KEY="YOUR_KEY"
export LLAMA_API_KEY="YOUR_KEY"   # if applicable
```

### Paths & inputs

Set where your inputs live:
```bash
export EXP1_INPUT_DIR="YOUR_PATH/inputs"
```

Recommended structure under `$EXP1_INPUT_DIR`:
```
$EXP1_INPUT_DIR/
├─ survey.csv
├─ run_level/
├─ aggregated/
│  ├─ categorical_nd/
│  ├─ multiple_peroption_majority/
│  ├─ multiple_exactset/
│  ├─ multiple_bayes_peroption/
│  ├─ likert_median/
│  └─ open_gsa/
├─ distributions_raw/
├─ aggregated_distributions/
├─ metrics_raw/
└─ metrics_aggregated/
```

### API driver

```bash
cd src/api
python main.py
# Optional: choose output dir for combined results
export API_RESULTS_DIR="outputs/exp1"
```

### Convert results to CSV

```bash
python -m src.utils.json2csv   --results-json "YOUR_PATH/results.json"   --template-csv "YOUR_PATH/survey.csv"   --output-csv "YOUR_PATH/final_results.csv"
```

### Reporting (Experiment 1)

```bash
python src/reporting/report_exp1.py   --input-dir "$EXP1_INPUT_DIR"   --out-dir   "outputs"   --question-types "configs/question_types.json"   --fig-format pdf
```
