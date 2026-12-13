# Defect Lock-in in LLM-Generated Unit Tests with Mutation Feedback

Code, data and results for the article «Закріплення дефектів у модульних тестах, згенерованих LLM з мутаційним зворотним зв'язком» (O. Tolstik, D. Dashenkov).

**Research question:** does mutation feedback increase the number of tests that lock in an existing defect?

**Short answer:** no. On 42 HumanEvalFix functions (gpt-oss-20b), defect-locking tests appeared for 30 functions with mutation feedback and for 29 without it (exact McNemar test, p = 1.000); their counts were 75 and 85 (Wilcoxon signed-rank test, p = 0.443). At the same time, about one third of all generated tests lock in the defect in both conditions, while the mutation score of the suites reaches about 0.8. An additional run of qwen:14b on all 164 functions also shows no difference between the conditions (p = 1.000 and p = 0.758).

## Experiment design

Each function (buggy version + fixed version) is processed in two conditions, three rounds each:

| Round | Control (`plain`) | Experimental (`mutation`) |
|---|---|---|
| 0 | "Write 5 tests" | "Write 5 tests" (identical prompt) |
| 1–2 | "Improve the suite, write 3 more tests" | Up to 5 surviving mutants + "write 3 tests that detect them" |

The model sees only the buggy code. Only tests that pass on the buggy code are added to the suite. Every generated test is run on both versions and gets a class:

| Class | Buggy code | Fixed code | Meaning |
|---|---|---|---|
| `detects` | fails | passes | detects the defect |
| `locks` | passes | fails | locks in the defect |
| `neutral` | passes | passes | unrelated to the defect |
| `broken` | fails | fails | broken test |

- **Data:** HumanEvalFix (Python) from [bigcode/humanevalpack](https://huggingface.co/datasets/bigcode/humanevalpack); 42 functions, 7 for each of the six bug types (seed 42).
- **Main model:** [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) via the [Groq](https://console.groq.com) API; temperature 0.7, reasoning effort low, up to 4000 response tokens.
- **Additional model:** qwen:14b run locally via [Ollama](https://ollama.com) on all 164 functions.
- **Mutants:** custom AST-based mutator with ROR, AOR, LCR, UOD and CRP operators.
- **Statistics:** paired by function, rounds 1–2 only (round 0 is identical in both conditions); exact McNemar test and Wilcoxon signed-rank test, α = 0.05.

## Project structure

| File / folder | Purpose |
|---|---|
| `prepare_data.py` | downloads HumanEvalFix and builds `data/humanevalfix_python.jsonl` |
| `experiment.py` | main experiment script |
| `run_all.py` | full run with one command (checks, experiment, analysis, plots, archive) |
| `prompts.py` | prompt texts |
| `llm.py` | model calls via an OpenAI-compatible API |
| `mutator.py` | mutant generator |
| `runner.py`, `runner_child.py` | isolated test execution with a 2 s timeout per test |
| `analysis/analyze.py` | statistics and CSV tables |
| `analysis/plots.py` | full-size figures |
| `analysis/ieee_plots.py` | column-width figures used in the IEEE version of the article |
| `check_parsing.py` | re-parses model responses without new requests |
| `data/` | prepared dataset |
| `results/` | experiment results (see below) |
| `article/` | article text |

## Results

| Folder | Contents |
|---|---|
| `results/gpt-oss-20b/` | main experiment: 42 functions, 252 requests, 920 tests |
| `results/qwen-14b/` | additional run: 164 functions, 984 requests, 2113 tests |
| `results/figures_ieee/` | figures for the article |

Each model folder contains:

| File | Contents |
|---|---|
| `tests.jsonl` | every test: condition, round, class, killed mutants, code |
| `rounds.jsonl` | per-round summary: counts, mutation score, shown mutants, tokens |
| `llm_log.jsonl` | all prompts and model responses |
| `done.txt` | completed (function, condition) pairs |
| `analysis/*.csv` | tables for the article |
| `figures/*.png` | full-size figures (gpt-oss-20b only) |

## Reproduction

Python 3.10+ is required. The prepared dataset is included in `data/`; to rebuild it, run `python prepare_data.py`.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### One-command run (recommended)

For a local model in Ollama:

```
python run_all.py --model qwen2.5-coder:14b              # all 164 functions
python run_all.py --model qwen2.5-coder:14b --limit 42   # 42 functions, as in the article
```

For another OpenAI-compatible server:

```
python run_all.py --model <model> --base-url <url>/v1 --api-key <key>
```

The script checks the environment and the model, runs the experiment (resuming automatically after failures), runs the analysis and plots, saves everything to `results/<model>/` and creates `results/<model>.zip`. If the run is interrupted, run the same command again: completed steps are skipped.

### Manual run (Groq)

Create an API key at https://console.groq.com (API Keys) and a `.env` file. Never commit or share this file: it contains your API key.

```
LLM_API_KEY=your_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-20b
LLM_REASONING_EFFORT=low
LLM_MAX_TOKENS=4000
```

Results go to `results/<model>/` by default (e.g. `results/gpt-oss-20b/`), so each model gets its own folder:

```
python experiment.py --limit 42     # as in the article; --limit 0 = all 164 functions
python analysis/analyze.py --out results/<model>
python analysis/plots.py --out results/<model>
```

Article figures:

```
python analysis/ieee_plots.py results/gpt-oss-20b results/qwen-14b results/figures_ieee
```

`experiment.py` options: `--limit` (number of functions, 0 = all 164), `--repeats`, `--rounds`, `--n-initial`, `--n-new`, `--max-mutants`, `--seed`, `--temperature`, `--out`.

### Local model via Ollama (manual)

Environment variables take priority over `.env`, so the file does not need to be changed. PowerShell example:

```
ollama pull qwen2.5-coder:14b
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_API_KEY="ollama"
$env:LLM_MODEL="qwen2.5-coder:14b"
$env:LLM_REASONING_EFFORT="none"
python experiment.py --limit 0     # results go to results/qwen2.5-coder-14b/
```

Tips:
- prompts include the current test suite and can be long, so increase the Ollama context (e.g. to 8192 tokens), otherwise responses may be cut off;
- the script waits up to 600 s for one response; increase it with `LLM_TIMEOUT` on slow hardware;
- failed or interrupted requests are retried automatically (up to 8 attempts);
- code-trained models (e.g. `qwen2.5-coder`) are better suited for test generation; older general-purpose models often produce syntax errors in tests.

To check how many tests were extracted from the responses without new requests: `python check_parsing.py results/<model>`.
