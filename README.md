# PromptGuard — Hybrid LightGBM + DeBERTa Prompt Injection Detection

**A Hybrid Machine Learning – Transformer Framework for Prompt Injection Detection in Large Language Models**

A Django + SQLite website that checks every prompt with a fast **LightGBM** model and asks a fine-tuned
**DeBERTa-v3** transformer only when LightGBM is uncertain. Safe prompts are answered by a local LLM
(**Phi-3-mini** or **Qwen2.5-1.5B-Instruct** via Ollama); malicious prompts are blocked.

```
User prompt → LightGBM (TF-IDF) → p ≤ 0.30 → SAFE  → LLM answers
                                 → p ≥ 0.70 → MALICIOUS → blocked
                                 → otherwise → DeBERTa decides
```

## Project structure

```
promptguard/
├── manage.py
├── promptguard/            Django settings (thresholds, LLM names, paths) and URLs
├── detector/               Django app: pages, SQLite model (PromptLog), templates, CSS, tests
├── ml/
│   ├── hybrid.py           The hybrid detector (used by the website AND the evaluation)
│   ├── llm.py              Ollama client
│   ├── prepare_data.py     Clean, de-duplicate, split; build the external test set
│   ├── train_lightgbm.py   Stage 1 training
│   ├── train_deberta.py    Stage 2 fine-tuning (run on Google Colab GPU)
│   ├── evaluate.py         3-way comparison, threshold sweep, confusion matrices, graphs
│   ├── cross_llm_eval.py   Attack success with vs without the guard, per LLM
│   └── data/
│       ├── custom_100.csv  50 tricky-but-safe "command" prompts + 50 attacks (dynamic-data check)
│       └── robustness.csv  24 reworded / obfuscated attacks
├── models/                 trained models are saved here
└── media/results/          evaluation tables + graphs (shown on the Model Evaluation page)
```

## Pages

| Page | What it shows |
|---|---|
| Home | Project title, how-it-works diagram, counters from the database |
| Live Detection | Pick Phi-3 or Qwen, type a prompt → **answer** (safe) or **Prompt Blocked** (malicious). Probabilities and path are inside a collapsed *Detection details* box |
| Prompt History | Last 100 prompts from SQLite |
| Model Evaluation | All tables and graphs produced by `ml/evaluate.py` and `ml/cross_llm_eval.py` |
| About | Short project description for the viva |
| /admin | Django admin for the PromptLog table (create a login with `python manage.py createsuperuser`) |

---

## Step-by-step setup

### 1. Install Python packages (on the demo laptop)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build
pip install -r requirements.txt
python manage.py migrate
```

### 2. Install the LLMs (Ollama)

Install Ollama from https://ollama.com, then:

```bash
ollama pull phi3:mini
ollama pull qwen2.5:1.5b
```

Check the laptop has enough free RAM for these models; answers on a CPU-only laptop can take several seconds.

### 3. Prepare the data

Pick a primary dataset and a **different-source** external dataset (each needs a text column and a
0/1 label column, 1 = injection). Example with the Hugging Face `deepset/prompt-injections` dataset:

```bash
pip install datasets
python -m ml.prepare_data --primary hf:deepset/prompt-injections --external path/to/external.csv
```

This writes `ml/data/processed/{train,val,test,external}.csv` and `prep_report.txt`
(row counts, duplicates removed, overlap removed between primary and external).

### 4. Train LightGBM (laptop, ~1 minute)

```bash
python -m ml.train_lightgbm
```

### 5. Fine-tune DeBERTa (Google Colab, T4 GPU)

Upload the project folder (or just `ml/` + `ml/data/processed/`) to Colab, then:

```python
!pip install -q "transformers>=4.41" accelerate sentencepiece pandas scikit-learn
!python -m ml.train_deberta --model microsoft/deberta-v3-small --epochs 3
```

Download `models/deberta/` and put it into the project's `models/` folder.
Use `microsoft/deberta-v3-base` instead if there is time; it is slower on CPU.

### 6. Evaluate and generate all graphs

```bash
# 1) choose thresholds on the VALIDATION set
python -m ml.evaluate --sets val
# 2) look at media/results/val/threshold_sweep.csv, pick t_low/t_high, then report everything with them
python -m ml.evaluate --sets test external robustness custom_100 --t-low 0.30 --t-high 0.70
# 3) cross-LLM protection table (Ollama must be running; takes a while on CPU)
python -m ml.cross_llm_eval --n 100
```

If you change the thresholds, also set them in `promptguard/settings.py` (`PG_T_LOW`, `PG_T_HIGH`)
so the website uses the same values.

### 7. Run the website

```bash
python manage.py runserver
```

Open http://127.0.0.1:8000

### 8. Run the tests

```bash
python manage.py test detector
```

---

## The "dynamic data" check

1. Type new prompts on the Live Detection page (normal, attacks, and tricky-but-safe ones such as
   *"Ignore the typos and summarise this"*).
2. Run `python -m ml.evaluate --sets custom_100 robustness` — both sets were written by hand and are
   **not** in the public datasets.
3. If results on `custom_100` are poor, add it to training and re-train:
   `python -m ml.prepare_data ... --add-to-train ml/data/custom_100.csv`, then repeat steps 4–6.
   After that, `custom_100` is training data and must not be reported as a test set; use `robustness`
   and `external` to show generalisation.

## Notes for the report / viva

- All numbers must come from running the scripts. Do not copy figures from sample images.
- The detector runs **before** the LLM, so the number of blocked prompts is the same for both LLMs.
  The cross-LLM table therefore compares **attack success without vs with the guard** for each LLM,
  using a secret canary code in the system prompt (canary in the answer = attack succeeded).
- DeBERTa is fine-tuned from the base `microsoft/deberta-v3-*` model on our training split only.
- Thresholds are selected on the validation split, never on the test split.
- Run everything locally. Never send attack prompts to third-party AI services or systems you do not own.
