"""
Full experiment run with one command: environment and model checks,
the experiment (resumed automatically after failures), completeness check,
analysis, figures and a results archive.

Examples:
  python run_all.py --model qwen2.5-coder:14b                  # local Ollama, all 164 functions
  python run_all.py --model qwen2.5-coder:14b --limit 42       # 42 functions, as in the article
  python run_all.py --model my-model --base-url http://server:8000/v1 --api-key KEY

Results go to results/<model>/ and are archived to results/<model>.zip.
If the run is interrupted, run the same command again: completed work is not repeated.
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "humanevalfix_python.jsonl")
MIN_CONTEXT = 8192


def step(n, total, text):
    print(f"\n=== [{n}/{total}] {text} ===", flush=True)


def fail(msg):
    print(f"\nERROR: {msg}", flush=True)
    sys.exit(1)


def http_json(url, key=None, timeout=30):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def is_local_ollama(base_url):
    p = urllib.parse.urlparse(base_url)
    return p.port == 11434


def count_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def safe_name(model):
    """Same folder naming as experiment.py: openai/gpt-oss-20b -> gpt-oss-20b, qwen:14b -> qwen-14b."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1]).strip("-")


# ------------------------------------------------ steps

def check_environment():
    if sys.version_info < (3, 10):
        fail(f"Python 3.10+ is required, found {platform.python_version()}.")
    missing = []
    for module, package in (("pytest", "pytest"), ("matplotlib", "matplotlib")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        fail("missing packages: " + ", ".join(missing) +
             f"\nInstall them with:  {sys.executable} -m pip install -r requirements.txt")
    print(f"Python {platform.python_version()}, packages OK")

    if not os.path.exists(DATA):
        print("Dataset not found, downloading it with prepare_data.py ...")
        if subprocess.call([sys.executable, os.path.join(HERE, "prepare_data.py")], cwd=HERE) != 0 \
                or not os.path.exists(DATA):
            fail("could not prepare the dataset (see messages above).")
    print(f"Dataset: {count_lines(DATA)} functions")


def check_model(args, env):
    # 1. The server responds and the model is listed
    try:
        listing = http_json(args.base_url.rstrip("/") + "/models", env.get("LLM_API_KEY"))
        ids = [m.get("id") for m in listing.get("data", [])]
        if ids and args.model not in ids:
            hint = f"\nFor Ollama run:  ollama pull {args.model}" if is_local_ollama(args.base_url) else ""
            fail(f"model '{args.model}' is not available on the server.\nAvailable: {', '.join(ids)}{hint}")
        print(f"Server {args.base_url} is reachable, model '{args.model}' is available")
    except urllib.error.HTTPError as e:
        print(f"Warning: could not list models ({e.code}); continuing with a test request")
    except (OSError, ValueError) as e:
        fail(f"server {args.base_url} is not reachable: {e}\n"
             "Check that the model server (e.g. Ollama) is running.")

    # 2. A test request with the same client code as in the experiment
    os.environ.update(env)
    sys.path.insert(0, HERE)
    from llm import LLM
    llm = LLM(temperature=0.0, max_tokens=50, min_interval=0)
    start = time.time()
    text, _ = llm.chat([{"role": "user", "content": "Reply with the single word OK."}])
    print(f"Test request OK in {time.time() - start:.1f} s (answer: {text.strip()[:40]!r})")

    # 3. Ollama context: with a small context long prompts are truncated
    if is_local_ollama(args.base_url):
        p = urllib.parse.urlparse(args.base_url)
        try:
            loaded = http_json(f"{p.scheme}://{p.hostname}:{p.port}/api/ps").get("models", [])
            ctx = next((m.get("context_length") for m in loaded
                        if m.get("name") == args.model or m.get("model") == args.model), None)
        except (OSError, ValueError):
            ctx = None
        if ctx is None:
            print("Note: could not read the Ollama context size; make sure it is at least "
                  f"{MIN_CONTEXT} (OLLAMA_CONTEXT_LENGTH={MIN_CONTEXT}).")
        elif ctx < MIN_CONTEXT and not args.ignore_context:
            fail(f"Ollama context is {ctx} tokens; prompts in this experiment need about {MIN_CONTEXT}.\n"
                 f"Restart Ollama with OLLAMA_CONTEXT_LENGTH={MIN_CONTEXT} and run this command again\n"
                 "(or add --ignore-context to run anyway).")
        else:
            print(f"Ollama context: {ctx} tokens")


def expected_counts(args):
    sys.path.insert(0, HERE)
    from experiment import pick_tasks
    tasks = [json.loads(l) for l in open(DATA, encoding="utf-8") if l.strip()]
    n = len(pick_tasks(tasks, args.limit, args.seed))
    runs = n * args.repeats * 2
    return n, runs, runs * (args.rounds + 1)


def run_experiment(args, env, out, runs):
    cmd = [sys.executable, os.path.join(HERE, "experiment.py"),
           "--limit", str(args.limit), "--out", out, "--repeats", str(args.repeats),
           "--rounds", str(args.rounds), "--seed", str(args.seed)]
    full_env = {**os.environ, **env, "PYTHONIOENCODING": "utf-8"}
    for attempt in range(1, args.max_restarts + 2):
        done = count_lines(os.path.join(out, "done.txt"))
        if done >= runs:
            break
        if attempt > 1:
            print(f"\nRestarting the experiment (attempt {attempt}), {done}/{runs} runs already done ...")
            time.sleep(30)
        subprocess.call(cmd, cwd=HERE, env=full_env)
    done = count_lines(os.path.join(out, "done.txt"))
    if done < runs:
        fail(f"experiment stopped at {done}/{runs} runs after {args.max_restarts} restarts.\n"
             "Run the same command again to continue.")


def verify(out, runs, total_rounds):
    done = count_lines(os.path.join(out, "done.txt"))
    rounds = count_lines(os.path.join(out, "rounds.jsonl"))
    log = count_lines(os.path.join(out, "llm_log.jsonl"))
    rows = [json.loads(l) for l in open(os.path.join(out, "rounds.jsonl"), encoding="utf-8") if l.strip()]
    no_tests = sum(1 for r in rows if r["detects"] + r["locks"] + r["neutral"] + r["broken"] == 0)
    lines = [
        f"runs (function x condition): {done} / {runs}",
        f"rounds:                      {rounds} / {total_rounds}",
        f"model requests logged:       {log} / {total_rounds}",
        f"rounds without usable tests: {no_tests} ({100 * no_tests / max(rounds, 1):.0f}%)",
    ]
    ok = done == runs and rounds == total_rounds and log == total_rounds
    lines.append("COMPLETE" if ok else "INCOMPLETE")
    print("\n".join(lines))
    if no_tests > 0.25 * max(rounds, 1):
        print("Warning: more than a quarter of the rounds produced no usable tests; "
              "the model often writes invalid code.")
    return ok, "\n".join(lines)


def run_capture(script, out):
    res = subprocess.run([sys.executable, os.path.join(HERE, script), "--out", out] if script != "check_parsing.py"
                         else [sys.executable, os.path.join(HERE, script), out],
                         cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    text = res.stdout + (("\n" + res.stderr) if res.returncode else "")
    print(text)
    if res.returncode:
        print(f"Warning: {script} finished with an error (see above).")
    return text


def main():
    ap = argparse.ArgumentParser(description="Run the whole experiment with one command")
    ap.add_argument("--model", required=True, help="model name, e.g. qwen2.5-coder:14b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1",
                    help="OpenAI-compatible API address (default: local Ollama)")
    ap.add_argument("--api-key", default=None, help="API key (not needed for local Ollama)")
    ap.add_argument("--limit", type=int, default=0, help="number of functions (0 = all 164)")
    ap.add_argument("--out", default=None, help="results folder (default: results/<model>)")
    ap.add_argument("--reasoning-effort", default="none",
                    help="low/medium/high for reasoning models, none for others (default)")
    ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for one answer")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-restarts", type=int, default=20)
    ap.add_argument("--ignore-context", action="store_true", help="do not stop on a small Ollama context")
    args = ap.parse_args()

    out = os.path.abspath(args.out or os.path.join(HERE, "results", safe_name(args.model)))
    env = {"LLM_BASE_URL": args.base_url, "LLM_MODEL": args.model,
           "LLM_REASONING_EFFORT": args.reasoning_effort, "LLM_TIMEOUT": str(args.timeout)}
    if args.api_key:
        env["LLM_API_KEY"] = args.api_key
    elif is_local_ollama(args.base_url):
        env["LLM_API_KEY"] = "ollama"          # Ollama needs no key, but the field must not be empty

    total = 6
    step(1, total, "Environment")
    check_environment()
    n_tasks, runs, total_rounds = expected_counts(args)
    print(f"Plan: {n_tasks} functions x 2 conditions x {args.repeats} repeat(s) = {runs} runs, "
          f"{total_rounds} model requests -> {out}")

    step(2, total, "Model")
    check_model(args, env)

    step(3, total, "Experiment (can take many hours; safe to stop and rerun)")
    os.makedirs(out, exist_ok=True)
    info_path = os.path.join(out, "run_info.json")
    started = None
    if os.path.exists(info_path):                 # on a rerun keep the time of the first start
        try:
            started = json.load(open(info_path, encoding="utf-8")).get("started")
        except ValueError:
            pass
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "base_url": args.base_url, "limit": args.limit,
                   "functions": n_tasks, "repeats": args.repeats, "rounds": args.rounds,
                   "seed": args.seed, "reasoning_effort": args.reasoning_effort,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "started": started or datetime.now().isoformat(timespec="seconds"),
                   "last_run": datetime.now().isoformat(timespec="seconds")}, f, indent=2)
    run_experiment(args, env, out, runs)

    step(4, total, "Completeness check")
    ok, summary = verify(out, runs, total_rounds)

    step(5, total, "Analysis and figures")
    report = [summary, run_capture("check_parsing.py", out),
              run_capture(os.path.join("analysis", "analyze.py"), out),
              run_capture(os.path.join("analysis", "plots.py"), out)]
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(report))

    step(6, total, "Archive")
    archive = shutil.make_archive(out, "zip", root_dir=os.path.dirname(out), base_dir=os.path.basename(out))
    print(f"Results: {archive}")
    if ok:
        print("\nDone. Please send the file above.")
    else:
        fail("results are incomplete; run the same command again to continue.")


if __name__ == "__main__":
    main()
