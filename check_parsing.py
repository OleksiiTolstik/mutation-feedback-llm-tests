"""
Перевірка розбору відповідей моделі: старий спосіб проти нового.

Бере вже збережені відповіді моделі (llm_log.jsonl) і рахує, скільки тестів
з них витягує старий розбір (одна синтаксична помилка = відкидається вся відповідь)
і новий (відкидається лише зламана частина). Запитів до моделі не робить.

  python check_parsing.py results_qwen14b
"""
import ast
import json
import os
import re
import sys

from experiment import split_tests

HERE = os.path.dirname(os.path.abspath(__file__))


def old_split_tests(text, entry_point, tag):
    """Старий розбір: якщо весь блок не розбирається, тестів немає."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    src = "\n\n".join(blocks) if blocks else text
    try:
        ast.parse(src)
    except SyntaxError:
        return []
    return split_tests(text, entry_point, tag)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results")
    data = os.path.join(HERE, "data", "humanevalfix_python.jsonl")
    entry = {}
    if os.path.exists(data):
        for line in open(data, encoding="utf-8"):
            if line.strip():
                t = json.loads(line)
                entry[t["task_id"]] = t["entry_point"]

    log = [json.loads(l) for l in open(os.path.join(out, "llm_log.jsonl"), encoding="utf-8") if l.strip()]
    old_total = new_total = old_empty = new_empty = changed = 0
    example = None
    for rec in log:
        ep = entry.get(rec["task_id"])
        if ep is None:   # без датасету: назва функції - останній def у коді запиту
            names = re.findall(r"^def (\w+)\(", rec["prompt"].split("```python", 1)[-1].split("```", 1)[0], re.M)
            ep = names[-1] if names else ""
        old = old_split_tests(rec["response"], ep, "r")
        new = split_tests(rec["response"], ep, "r")
        old_total += len(old)
        new_total += len(new)
        old_empty += not old
        new_empty += not new
        if len(new) != len(old):
            changed += 1
            if example is None:
                example = (rec["task_id"], rec["condition"], rec["round"], len(old), len(new))

    n = len(log)
    print(f"Folder: {out}")
    print(f"Model:  {log[0].get('model', '?') if log else '?'}")
    print(f"Responses: {n}")
    print(f"{'':28s}{'old':>8s}{'new':>8s}")
    print(f"{'tests extracted':28s}{old_total:8d}{new_total:8d}")
    print(f"{'responses without tests':28s}{old_empty:8d}{new_empty:8d}")
    print(f"responses where the result changed: {changed}")
    if example:
        print("example: {} {} round {}: old={} tests, new={} tests".format(*example))


if __name__ == "__main__":
    main()
