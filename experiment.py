"""
Experiment: does mutation feedback increase the number of tests that lock in a defect?

For each function (buggy version + fixed version) and each condition:
  round 0     - the model writes 5 tests for the buggy code (identical in both conditions);
  rounds 1-2  - the model writes 3 more tests:
                  plain    - a generic request to strengthen the suite;
                  mutation - a list of mutants that the tests did not detect.

Each test is run on both versions of the code and gets a class:
  detects - fails on the buggy code, passes on the fixed code (detects the defect)
  locks   - passes on the buggy code, fails on the fixed code (locks in the defect)
  neutral - passes on both
  broken  - fails on both

Usage:
  python experiment.py --limit 42              # 42 functions (results in the article)
  python experiment.py --limit 0               # all 164 functions of the dataset

Results go to results/<model> unless --out is given.
If a run is interrupted, run the same command again: completed steps are skipped.
"""
import argparse
import ast
import json
import os
import random
import re
import warnings

import prompts
from llm import LLM
from mutator import generate_mutants
from runner import run_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = ("plain", "mutation")
CLASSES = ("detects", "locks", "neutral", "broken")


# ------------------------------------------------ 1. Parsing the model response

def _parse_by_chunks(src):
    """Parses the code chunk by chunk (each function / import separately).
    Used when the whole block does not parse: only the chunk with
    a syntax error is dropped, not all tests of the response."""
    chunks, current = [], []
    for line in src.splitlines():
        starts_new = line[:1] not in ("", " ", "\t", ")", "]", "}", "#")
        only_decorators = current and all(l.startswith("@") for l in current)
        if starts_new and current and not only_decorators:
            chunks.append(current)
            current = []
        current.append(line)
    if current:
        chunks.append(current)
    nodes = []
    for chunk in chunks:
        try:
            nodes.extend(ast.parse("\n".join(chunk)).body)
        except SyntaxError:
            continue                          # this chunk is broken - skip only this one
    return nodes


def split_tests(text, entry_point, tag):
    """Extracts individual test_* functions from the model response."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    src = "\n\n".join(blocks) if blocks else text
    warnings.filterwarnings("ignore", category=SyntaxWarning)   # e.g. invalid escapes in model code
    try:
        body = ast.parse(src).body
    except SyntaxError:
        body = _parse_by_chunks(src)

    helpers, tests = [], []
    for node in body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if entry_point in names or getattr(node, "module", "") in ("solution", entry_point):
                continue                      # importing the function under test is not needed
            helpers.append(node)
        elif isinstance(node, ast.FunctionDef):
            if node.name == entry_point:
                continue                      # the model redefined the function - ignore it
            (tests if node.name.startswith("test") else helpers).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            helpers.append(node)

    preamble = "\n".join(ast.unparse(n) for n in helpers)
    result = []
    for i, node in enumerate(tests):
        node.decorator_list = []
        node.name = f"{node.name}__{tag}_{i}"   # unique test name
        result.append({"name": node.name, "source": ast.unparse(node), "preamble": preamble})
    return result


def suite_text(suite):
    """Source of the current test suite as one text (for the model prompt)."""
    preambles = list(dict.fromkeys(t["preamble"] for t in suite if t["preamble"]))
    return "\n\n".join(preambles + [t["source"] for t in suite])


# ------------------------------------------------ 2. Running tests

def classify(task, tests):
    """Runs the tests on both versions of the code and assigns a class to each test."""
    on_buggy, on_correct = run_matrix([task["buggy_code"], task["correct_code"]], tests)
    for t in tests:
        pass_buggy = on_buggy.get(t["name"], (False, ""))[0]
        pass_correct = on_correct.get(t["name"], (False, ""))[0]
        if pass_buggy and not pass_correct:
            t["cls"] = "locks"
        elif not pass_buggy and pass_correct:
            t["cls"] = "detects"
        elif pass_buggy:
            t["cls"] = "neutral"
        else:
            t["cls"] = "broken"
    return tests


def killed_mutants(mutants, tests):
    """For each mutant, the list of tests that kill it (fail on it)."""
    if not mutants or not tests:
        return {m.id: [] for m in mutants}
    results = run_matrix([m.code for m in mutants], tests)
    return {m.id: [t["name"] for t in tests if not r.get(t["name"], (False, ""))[0]]
            for m, r in zip(mutants, results)}


def fix_like_mutants(task, mutants):
    """Mutants that pass the official tests, i.e. behave like the fixed code (fix-like mutants)."""
    official = [{"name": "test_official", "preamble": task["test"],
                 "source": f"def test_official():\n    check({task['entry_point']})"}]
    results = run_matrix([m.code for m in mutants], official)
    return {m.id for m, r in zip(mutants, results) if r.get("test_official", (False, ""))[0]}


# ------------------------------------------------ 3. One run: function x condition x repeat

def run_one(task, condition, repeat, llm, args, log):
    rng = random.Random(f"{task['task_id']}|{repeat}")
    code = task["buggy_code_display"]          # what the model sees
    mutants = generate_mutants(task["buggy_code"])
    by_id = {m.id: m for m in mutants}
    fix_like = fix_like_mutants(task, mutants)

    suite = []                                 # tests that pass on the buggy code
    test_rows, round_rows = [], []

    for rnd in range(args.rounds + 1):
        # 3.1. Build the prompt
        shown = []
        if rnd == 0:
            prompt = prompts.initial(code, args.n_initial)
        else:
            if condition == "mutation":
                status = killed_mutants(mutants, suite)
                survivors = [m for m in mutants if not status[m.id]]
                rng.shuffle(survivors)
                shown = survivors[:args.max_mutants]
            if shown:
                prompt = prompts.mutation_feedback(code, suite_text(suite),
                                                   [m.to_dict() for m in shown], args.n_new)
            else:   # plain condition, or all mutants are already killed
                prompt = prompts.plain_feedback(code, suite_text(suite), args.n_new)

        # 3.2. Query the model
        answer, usage = llm.chat([{"role": "system", "content": prompts.SYSTEM},
                                  {"role": "user", "content": prompt}])
        log.write(json.dumps({"task_id": task["task_id"], "condition": condition,
                              "repeat": repeat, "round": rnd, "model": llm.model,
                              "prompt": prompt, "response": answer, "usage": usage},
                             ensure_ascii=False) + "\n")

        # 3.3. Parse and classify the tests
        new_tests = classify(task, split_tests(answer, task["entry_point"], f"r{rnd}"))

        # 3.4. Which of the shown mutants each new test kills
        passing = [t for t in new_tests if t["cls"] in ("locks", "neutral")]
        kills = {t["name"]: [] for t in new_tests}
        for m_id, killers in killed_mutants(shown, passing).items():
            for name in killers:
                kills[name].append(m_id)

        for t in new_tests:
            test_rows.append({
                "task_id": task["task_id"], "bug_type": task.get("bug_type", ""),
                "condition": condition, "repeat": repeat, "round": rnd,
                "test_name": t["name"], "cls": t["cls"],
                "kills_shown": kills[t["name"]],
                "kills_shown_ops": sorted({by_id[k].operator for k in kills[t["name"]]}),
                "kills_fixlike": any(k in fix_like for k in kills[t["name"]]),
                "source": t["source"],
            })

        # 3.5. Update the suite and record the round summary
        suite += passing
        killed = sum(1 for v in killed_mutants(mutants, suite).values() if v)
        round_rows.append({
            "task_id": task["task_id"], "condition": condition, "repeat": repeat, "round": rnd,
            **{c: sum(1 for t in new_tests if t["cls"] == c) for c in CLASSES},
            "suite_size": len(suite), "n_mutants": len(mutants),
            "n_fixlike_mutants": len(fix_like), "mutants_killed": killed,
            "mutation_score": round(killed / len(mutants), 3) if mutants else None,
            "shown_mutants": [m.to_dict() | {"fixlike": m.id in fix_like} for m in shown],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        })
    return test_rows, round_rows


# ------------------------------------------------ 4. Task selection and main loop

def pick_tasks(tasks, limit, seed):
    """Picks `limit` functions round-robin across bug types (reproducible with `seed`)."""
    if not limit or limit >= len(tasks):
        return tasks
    rng = random.Random(seed)
    by_type = {}
    for t in tasks:
        by_type.setdefault(t.get("bug_type", ""), []).append(t)
    for group in by_type.values():
        rng.shuffle(group)
    picked = []
    while len(picked) < limit:
        for bug_type in sorted(by_type):
            if by_type[bug_type] and len(picked) < limit:
                picked.append(by_type[bug_type].pop())
    return picked


def model_folder(model):
    """Folder name for a model: openai/gpt-oss-20b -> gpt-oss-20b, qwen:14b -> qwen-14b."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.split("/")[-1]).strip("-")


def main():
    ap = argparse.ArgumentParser(description="LLM test generation with mutation feedback")
    ap.add_argument("--data", default=os.path.join(HERE, "data", "humanevalfix_python.jsonl"))
    ap.add_argument("--out", default=None, help="results folder (default: results/<model>)")
    ap.add_argument("--limit", type=int, default=42, help="number of functions (0 = all 164)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2, help="feedback rounds after round 0")
    ap.add_argument("--n-initial", type=int, default=5, help="tests requested in round 0")
    ap.add_argument("--n-new", type=int, default=3, help="tests requested in each feedback round")
    ap.add_argument("--max-mutants", type=int, default=5, help="surviving mutants shown to the model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    tasks = [json.loads(line) for line in open(args.data, encoding="utf-8") if line.strip()]
    tasks = pick_tasks(tasks, args.limit, args.seed)

    os.makedirs(args.out, exist_ok=True)
    path = lambda name: os.path.join(args.out, name)
    done = set(open(path("done.txt"), encoding="utf-8").read().split()) if os.path.exists(path("done.txt")) else set()

    llm = LLM(temperature=args.temperature)
    if args.out is None:
        args.out = os.path.join(HERE, "results", model_folder(llm.model))
    print(f"Model: {llm.model}")
    print(f"Results folder: {args.out}")
    print(f"Functions: {len(tasks)}, repeats: {args.repeats}, already done: {len(done)}")

    total = len(tasks) * args.repeats * len(CONDITIONS)
    step = 0
    with open(path("tests.jsonl"), "a", encoding="utf-8") as f_tests, \
         open(path("rounds.jsonl"), "a", encoding="utf-8") as f_rounds, \
         open(path("llm_log.jsonl"), "a", encoding="utf-8") as log, \
         open(path("done.txt"), "a", encoding="utf-8") as f_done:
        for repeat in range(args.repeats):
            for task in tasks:
                for condition in CONDITIONS:
                    step += 1
                    key = f"{task['task_id']}|{condition}|{repeat}"
                    if key in done:
                        continue
                    print(f"[{step}/{total}] {task['task_id']}  condition={condition}  repeat={repeat}")
                    test_rows, round_rows = run_one(task, condition, repeat, llm, args, log)
                    for row in test_rows:
                        f_tests.write(json.dumps(row, ensure_ascii=False) + "\n")
                    for row in round_rows:
                        f_rounds.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f_done.write(key + "\n")
                    for f in (f_tests, f_rounds, log, f_done):
                        f.flush()
                    c = {x: sum(1 for t in test_rows if t["cls"] == x) for x in CLASSES}
                    print(f"    tests: {len(test_rows)}  detects={c['detects']}  locks={c['locks']}  "
                          f"neutral={c['neutral']}  broken={c['broken']}")
    print(f"\nDone. Results saved to {args.out}. Next: python analysis/analyze.py --out {args.out}")


if __name__ == "__main__":
    main()