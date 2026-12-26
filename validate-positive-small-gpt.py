import argparse
import json
import os
import re
import shlex
import sys
import unicodedata
import time
from pathlib import Path

import requests
from datasets import load_dataset


DEFAULT_JUDGE_MODEL = "gpt-oss-120b"
DEFAULT_JUDGE_ENDPOINT = (
    "https://gpt-oss-120b.endpoints.kepler.ai.cloud.ovh.net/api/openai_compat/v1"
)
DEFAULT_JUDGE_SYSTEM = "Tu es un assistant utile qui repond de facon concise."

_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _enable_line_buffering():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)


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


def _normalize_text(text):
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = " ".join(normalized.split())
    return normalized.strip()


def _clean_text(text):
    text = _SPECIAL_TOKEN_RE.sub(" ", text)
    return _normalize_text(text)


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


def _discover_runs(answers_root):
    variants = []
    if not answers_root.is_dir():
        return variants

    checkpoint_variants = []
    for entry in answers_root.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if name == "base":
            variants.append((0, -1, name, entry))
            continue
        if name == "final":
            variants.append((2, sys.maxsize, name, entry))
            continue
        if not name.startswith("checkpoint-"):
            continue
        try:
            step = int(name.split("-", 1)[1])
        except ValueError:
            continue
        checkpoint_variants.append((step, name, entry))

    for step, name, entry in sorted(checkpoint_variants):
        variants.append((1, step, name, entry))

    variants.sort(key=lambda item: (item[0], item[1], item[2]))
    return [(label, path) for _, _, label, path in variants]


def _answer_filename(row):
    return (
        f"assistant-{row['origin']}-{row['id']}-positive-"
        f"{row['variant_q']}-{row['variant_a']}.txt"
    )


def _load_generated_answer(answer_dir: Path, row):
    path = answer_dir / _answer_filename(row)
    if not path.is_file():
        raise FileNotFoundError(f"Missing answer file: {path}")
    return _clean_text(path.read_text(encoding="utf-8"))


def _extract_json_object(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in judge response: {text!r}")
    return json.loads(text[start : end + 1])


def _pick_token():
    return (
        os.environ.get("OVH_AI_TOKEN")
        or os.environ.get("OVH_API_TOKEN")
        or os.environ.get("OVH_TOKEN")
    )


def _call_judge(endpoint, model, token, question, reference, generated, temperature):
    return _call_judge_with_retries(
        endpoint=endpoint,
        model=model,
        token=token,
        question=question,
        reference=reference,
        generated=generated,
        temperature=temperature,
        max_retries=5,
        initial_retry_delay=2.0,
    )


def _call_judge_once(endpoint, model, token, question, reference, generated, temperature):
    url = endpoint.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    user_prompt = (
        "Tu es un evaluateur strict de qualite de reponse FAQ.\n\n"
        f"Question posee : {question}\n\n"
        f"Reponse de reference : {reference}\n\n"
        f"Reponse du modele : {generated}\n\n"
        "Evalue si la reponse du modele est factuellement correcte et complete "
        "par rapport a la reference.\n"
        'Reponds UNIQUEMENT avec un JSON valide sur une seule ligne, sans texte additionnel : '
        '{"score": X, "reason": "..."}\n'
        "ou X est un float entre 0.0 et 1.0.\n"
        "Regles: 1.0 = correcte et complete; 0.7 = correcte mais incomplete; "
        "0.3 = partiellement correcte; 0.0 = incorrecte, hors-sujet ou hallucination."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": DEFAULT_JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=600)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"OVH judge request failed: {exc}; body={response.text}") from exc

    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError(f"Unexpected OVH response shape: {data}") from exc

    judge = _extract_json_object(content)
    score = float(judge["score"])
    reason = str(judge.get("reason", "")).strip()
    return score, reason


def _call_judge_with_retries(
    endpoint,
    model,
    token,
    question,
    reference,
    generated,
    temperature,
    max_retries,
    initial_retry_delay,
):
    last_error = None
    for attempt in range(1, max_retries + 1):
        try:
            return _call_judge_once(
                endpoint=endpoint,
                model=model,
                token=token,
                question=question,
                reference=reference,
                generated=generated,
                temperature=temperature,
            )
        except (requests.RequestException, RuntimeError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt < max_retries:
                delay = initial_retry_delay * (2 ** (attempt - 1))
                print(
                    f"[warn] Judge call failed on attempt {attempt}/{max_retries}: {exc}"
                    f" | retrying in {delay:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue

    print(
        f"[warn] Judge call failed after {max_retries} attempts: {last_error};"
        " continuing with score=0.000",
        file=sys.stderr,
        flush=True,
    )
    return 0.0, "judge unavailable after retries"


def main():
    _enable_line_buffering()

    parser = argparse.ArgumentParser(
        description=(
            "Valide le finetuning sur les exemples positifs en utilisant des reponses "
            "precomputees depuis --answers-dir puis un juge OVH gpt-oss:120b."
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
        "--max-positive-examples",
        type=int,
        default=None,
        help="Limite le nombre d'exemples positifs a analyser pour un test rapide.",
    )
    parser.add_argument(
        "--judge-endpoint",
        type=str,
        default=os.environ.get("OVH_AI_ENDPOINT", DEFAULT_JUDGE_ENDPOINT),
        help="Endpoint OVH OpenAI-compatible utilise pour le juge.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=DEFAULT_JUDGE_MODEL,
        help="Nom du modele juge OVH.",
    )
    parser.add_argument(
        "--judge-temperature",
        type=float,
        default=0.0,
        help="Temperature utilisee pour le juge.",
    )
    args = parser.parse_args()

    params_path = os.environ.get("PARAMS_CFG", "params-small.cfg")
    if not os.path.isabs(params_path):
        params_path = os.path.join(os.path.dirname(__file__), params_path)
    params = _load_params(params_path)

    dataset_name = args.dataset_name or _get_param(params, "var_dataset_name")
    split_name, dataset_split = _select_split(dataset_name, args.split)
    positive_dataset = dataset_split.filter(lambda row: row["type"] == "positive")
    if args.max_positive_examples is not None:
        if args.max_positive_examples <= 0:
            raise ValueError("--max-positive-examples must be a positive integer")
        positive_dataset = positive_dataset.select(
            range(min(args.max_positive_examples, len(positive_dataset)))
        )

    if len(positive_dataset) == 0:
        raise RuntimeError(f"No positive examples found in split {split_name!r}.")

    token = _pick_token()
    if not token:
        raise RuntimeError(
            "Missing OVH token: set OVH_AI_TOKEN, OVH_API_TOKEN, or OVH_TOKEN."
        )

    answers_dir = args.answers_dir.expanduser().resolve()
    runs = _discover_runs(answers_dir)
    if not runs:
        raise RuntimeError(f"No answer directories found in {answers_dir}.")

    print(f"Dataset: {dataset_name}")
    print(f"Selected split: {split_name}", flush=True)
    print(f"Positive examples: {len(positive_dataset)} / {len(dataset_split)}", flush=True)
    print(f"Judge: {args.judge_model} @ {args.judge_endpoint}", flush=True)
    print(f"Answers dir: {answers_dir}", flush=True)
    print("Models under test:", flush=True)
    for label, path in runs:
        print(f"- {label}: {path}", flush=True)

    summary = {}
    for label, path in runs:
        scores = []
        failures = []
        total = len(positive_dataset)

        for idx, row in enumerate(positive_dataset):
            prefix = f"[split={split_name}][checkpoint={label}] {idx + 1}/{total}"
            generated = _load_generated_answer(path, row)
            score, _reason = _call_judge(
                endpoint=args.judge_endpoint,
                model=args.judge_model,
                token=token,
                question=row["user"],
                reference=row["assistant"],
                generated=generated,
                temperature=args.judge_temperature,
            )
            scores.append(score)
            print(f"{prefix} -> {score:.3f}", flush=True)
            if score < 1.0:
                failures.append(
                    {
                        "index": idx,
                        "question": row["user"],
                        "score": score,
                        "reason": _reason,
                    }
                )

        average_score = sum(scores) / len(scores) if scores else 0.0
        summary[label] = {
            "total": total,
            "average_score": average_score,
            "failures": failures,
        }

    print(flush=True)
    for label, data in summary.items():
        print(f"== {label} ==", flush=True)
        print(f"Average score: {data['average_score']:.3f}", flush=True)
        if data["failures"]:
            print("Non-perfect scores:", flush=True)
            for failure in data["failures"][:5]:
                print(
                    f"- {failure['index'] + 1}/{data['total']} score={failure['score']:.3f}"
                    f" | {failure['question']}",
                    flush=True,
                )
        else:
            print("All positive examples received a score of 1.0.", flush=True)
        print(flush=True)


if __name__ == "__main__":
    main()
