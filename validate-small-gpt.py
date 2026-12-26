import argparse
import os
import re
import shlex
import sys
import unicodedata
from pathlib import Path

from datasets import load_dataset


_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_ANSWER_FILENAME_RE = re.compile(
    r"^(?P<part>assistant|question|thinking)-(?P<origin>faq|web|synth)-"
    r"(?P<id>\d+)-(?P<type>negative|positive)-(?P<variant_q>\d+)-(?P<variant_a>\d+)\.txt$"
)


def _coerce_value(raw):
    lowered = raw.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def _load_params(path):
    params = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            tokens = shlex.split(stripped)
            if not tokens or "=" not in tokens[0]:
                continue
            key, first_value = tokens[0].split("=", 1)
            values = [first_value] + tokens[1:]
            if len(values) == 1:
                params[key] = _coerce_value(values[0])
            else:
                params[key] = [_coerce_value(v) for v in values]
    return params


def _get_param(params, key, default=None, required=True):
    if key in params:
        return params[key]
    if required:
        raise ValueError(f"Missing required parameter: {key}")
    return default


def _enable_line_buffering():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)


def _normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = " ".join(normalized.split())
    return normalized.strip()


def _strip_special_tokens(text):
    return _SPECIAL_TOKEN_RE.sub(" ", text)


def _clean_text(text):
    return _normalize_text(_strip_special_tokens(text))


def _select_split(dataset_name, requested_split):
    dataset_dict = load_dataset(dataset_name)
    available_splits = list(dataset_dict.keys())

    if requested_split:
        if requested_split not in dataset_dict:
            raise ValueError(
                f"Unknown split {requested_split!r}. Available splits: {', '.join(available_splits)}"
            )
        return requested_split, dataset_dict[requested_split]

    print(f"Available splits for {dataset_name}:")
    for split_name in available_splits:
        print(f"- {split_name}: {len(dataset_dict[split_name])} rows")

    while True:
        chosen = input("Choose a split to validate: ").strip()
        if chosen in dataset_dict:
            return chosen, dataset_dict[chosen]
        print(f"Unknown split {chosen!r}. Valid options: {', '.join(available_splits)}")


def _discover_answer_runs(answers_dir):
    candidates = []
    if not answers_dir.is_dir():
        return candidates

    for entry in answers_dir.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if name == "base":
            candidates.append((0, -1, name, entry))
            continue
        if name == "final":
            candidates.append((2, sys.maxsize, name, entry))
            continue
        if not name.startswith("checkpoint-"):
            continue
        try:
            step = int(name.split("-", 1)[1])
        except ValueError:
            continue
        candidates.append((1, step, name, entry))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(label, path) for _, _, label, path in candidates]


def _answer_filename(row):
    return (
        f"assistant-{row['origin']}-{row['id']}-negative-"
        f"{row['variant_q']}-{row['variant_a']}.txt"
    )


def _load_answer_text(answer_dir, row):
    filename = _answer_filename(row)
    path = answer_dir / filename
    if not path.is_file():
        return None, path
    return path.read_text(encoding="utf-8"), path


def _format_result_line(index, total, question, expected, got, ok):
    status = "OK" if ok else "FAIL"
    return (
        f"[{status}] {index + 1}/{total} | {question}\n"
        f"  expected: {expected}\n"
        f"  got     : {got}"
    )


def main():
    _enable_line_buffering()

    parser = argparse.ArgumentParser(
        description=(
            "Valide les reponses negatives a partir des fichiers de sortie stockes "
            "dans --answers-dir."
        )
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split du dataset a analyser. Si omis, une selection interactive est proposee.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Nom du dataset Hugging Face. Par defaut, celui du fichier de parametres.",
    )
    parser.add_argument(
        "--answers-dir",
        type=Path,
        required=True,
        help=(
            "Repertoire racine contenant base/, checkpoint-*/ et final/ avec les "
            "fichiers de reponses."
        ),
    )
    parser.add_argument(
        "--max-negative-examples",
        type=int,
        default=None,
        help=(
            "Limite le nombre d'exemples negative a analyser. "
            "Utile pour valider rapidement le script."
        ),
    )
    args = parser.parse_args()

    params_path = os.environ.get("PARAMS_CFG", "params-small.cfg")
    if not os.path.isabs(params_path):
        params_path = os.path.join(os.path.dirname(__file__), params_path)
    params = _load_params(params_path)

    dataset_name = args.dataset_name or _get_param(params, "var_dataset_name")
    split_name, dataset_split = _select_split(dataset_name, args.split)
    negative_dataset = dataset_split.filter(lambda row: row["type"] == "negative")
    if args.max_negative_examples is not None:
        if args.max_negative_examples <= 0:
            raise ValueError("--max-negative-examples must be a positive integer")
        negative_dataset = negative_dataset.select(
            range(min(args.max_negative_examples, len(negative_dataset)))
        )

    if len(negative_dataset) == 0:
        raise RuntimeError(f"No negative examples found in split {split_name!r}.")

    answers_dir = args.answers_dir.expanduser().resolve()
    runs = _discover_answer_runs(answers_dir)
    if not runs:
        raise RuntimeError(f"No answer directories found in {answers_dir}.")

    print(f"Dataset: {dataset_name}", flush=True)
    print(f"Selected split: {split_name}", flush=True)
    print(f"Negative examples: {len(negative_dataset)} / {len(dataset_split)}", flush=True)
    print(f"Answers dir: {answers_dir}", flush=True)
    print("Runs under test:", flush=True)
    for label, path in runs:
        print(f"- {label}: {path}", flush=True)

    results = {}
    for label, path in runs:
        correct = 0
        failures = []
        total = len(negative_dataset)

        for idx, row in enumerate(negative_dataset):
            prefix = f"[split={split_name}][checkpoint={label}] {idx + 1}/{total}"
            expected = _clean_text(row["assistant"])
            got_text, file_path = _load_answer_text(path, row)
            if got_text is None:
                ok = False
                got = f"<missing file: {file_path.name}>"
            else:
                got = _clean_text(got_text)
                ok = got == expected

            print(f"{prefix} -> {'OK' if ok else 'FAIL'}", flush=True)
            if ok:
                correct += 1
            else:
                failures.append(
                    {
                        "index": idx,
                        "question": row["user"],
                        "expected": expected,
                        "got": got,
                    }
                )

        results[label] = {
            "correct": correct,
            "total": total,
            "failures": failures,
        }

    print(flush=True)
    for label, summary in results.items():
        correct = summary["correct"]
        total = summary["total"]
        accuracy = correct / total if total else 0.0
        print(f"== {label} ==", flush=True)
        print(f"Accuracy: {correct}/{total} ({accuracy:.2%})", flush=True)
        if summary["failures"]:
            print("First mismatches:", flush=True)
            for failure in summary["failures"][:5]:
                print(
                    _format_result_line(
                        failure["index"],
                        total,
                        failure["question"],
                        failure["expected"],
                        failure["got"],
                        False,
                    ),
                    flush=True,
                )
        else:
            print("All negative examples matched the expected response.", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
