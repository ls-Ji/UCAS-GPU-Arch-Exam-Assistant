"""Evaluate local Ollama models on identical evidence. No training or prediction logs."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

from ask import App, context_for
from reader import MODELS, parse_choices


def cases(path, app, without_context):
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        q = row["q"].strip()
        choice = parse_choices(q)
        key = row["answer"].strip().upper()
        if (
            not choice
            or len(q) > 2400
            or not key
            or len(set(key)) != len(key)
            or not set(key) <= {item["letter"] for item in choice["options"]}
        ):
            raise ValueError(f"第 {i} 行题目或答案格式有误")
        context = ""
        if not without_context:
            found = app.handle({"action": "search", "q": q})
            if found["warning"]:
                raise ValueError(found["warning"])
            context = context_for(found["hits"])
        rows.append((q, choice, context, set(key)))
    if not rows:
        raise ValueError("没有找到测试题")
    return rows


def evaluate(reader, model, rows):
    correct = 0
    uncertain = 0
    times = []
    for q, choice, context, key in rows:
        start = monotonic()
        result = reader.solve(model, q, choice, context)
        times.append(monotonic() - start)
        if result.get("bad") or result["pending"]:
            uncertain += 1
        elif set(result["pick"]) == key:
            correct += 1
    return correct, uncertain, median(times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text_dir", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=["8b"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--hybrid", action="store_true")
    group.add_argument("--without-context", action="store_true")
    args = parser.parse_args()
    try:
        app = App(args.text_dir, hybrid=args.hybrid)
        rows = cases(args.questions, app, args.without_context)
        print(
            f"{len(rows)} 题，{sum(bool(r[2]) for r in rows)} 题包含课件摘录。已关闭公式和参数核对。"
        )
        for model in args.models:
            correct, uncertain, elapsed = evaluate(app.reader, model, rows)
            print(
                f"{MODELS[model]}  整题正确 {correct}/{len(rows)}  含待核对 {uncertain}  回答耗时中位数 {elapsed:.2f} 秒",
                flush=True,
            )
    except (
        KeyError,
        ValueError,
        OSError,
        RuntimeError,
        AttributeError,
        TypeError,
    ) as exc:
        parser.exit(1, f"SlideTrace: {exc}\n")


if __name__ == "__main__":
    main()
