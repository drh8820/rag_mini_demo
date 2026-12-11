'''Edit the settings below, then run this file to evaluate the validator.'''

import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


# Edit these settings before running the script. Relative paths start in this file's directory.
PAIRS_FILE = "spike_validator.json"
CORPUS_FILE = "corpus_spike.json"
RESULTS_DIR = "spike_validator_results"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017:deepinfra"
BASE_URL = "https://router.huggingface.co/v1"


# The prompt must instruct the model to return {"label": "SUPPORTED", "reason": "..."}
# or {"label": "NOT_SUPPORTED", "reason": "..."}.
VALIDATOR_PROMPT = """
Does the passage ESTABLISH the statement? Answer SUPPORTED only if the
statement follows from what the passage actually says. Answer
NOT_SUPPORTED if the passage is merely on the same topic, if it records
someone proposing or considering the statement rather than it being so,
if it states the statement conditionally, or if it says something weaker.

The passage is a record of what individuals said in a discussion, not a
record of decisions. If the statement asserts a settled state of affairs,
answer SUPPORTED only if the passage shows it was decided — not merely
asserted by one participant. If the statement attributes a view to a
participant, SUPPORTED requires only that the passage show they held it.

Statement: {claim}
Passage: {cited messages}

Answer only with these two JSON format: { "reason": "The passage ...", "label": "SUPPORTED" } or { "reason": "The passage ...", "label": "NOT_SUPPORTED" }
"""


ROOT = Path(__file__).resolve().parent
LABELS = {"SUPPORTED", "NOT_SUPPORTED"}


def load_cases(pairs_path: Path, corpus_path: Path) -> list[dict]:
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))["val_pairs"]
    messages = json.loads(corpus_path.read_text(encoding="utf-8"))["messages"]
    bodies = {}
    for message in messages:
        message_id, body = message["id"], message["body"]
        if message_id in bodies:
            raise ValueError(f"Duplicate message ID in the corpus ({message_id}).")
        if not isinstance(body, str):
            raise ValueError(f"The body of message {message_id} must be a string.")
        bodies[message_id] = body

    if len(pairs) != 28:
        raise ValueError(f"Expected 28 pairs, but found {len(pairs)}.")
    cases = []
    for index, pair in enumerate(pairs, start=1):
        if pair["label"] not in LABELS:
            raise ValueError(f"Invalid label in case {index}.")
        if not isinstance(pair["claim"], str) or not pair["claim"].strip():
            raise ValueError(f"The claim in case {index} must be a non-empty string.")
        ids = pair["referece"]  # Use the field spelling from the pairs file.
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"The 'referece' field in case {index} must be a non-empty list of IDs.")
        references = []
        for message_id in ids:
            if not isinstance(message_id, str) or message_id not in bodies:
                raise ValueError(f"Invalid reference ID ({message_id}) in case {index}.")
            references.append({"id": message_id, "body": bodies[message_id]})
        cases.append({
            "index": index,
            "claim": pair["claim"],
            "referece": ids,
            "label": pair["label"],
            "catagory": pair.get("catagory", ""),
            "references": references,
        })
    return cases


def build_messages(case: dict, prompt: str) -> list[dict]:
    # Send only the claim and its cited messages to the validator.
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": json.dumps({
                "claim": case["claim"],
                "references": case["references"],
            }, ensure_ascii=False),
        },
    ]


def parse_prediction(raw: str) -> tuple[str, str]:
    result = json.loads(raw)
    if not isinstance(result, dict) or result.get("label") not in LABELS:
        raise ValueError('The model must return a JSON object with a label of "SUPPORTED" or "NOT_SUPPORTED".')
    if not isinstance(result.get("reason"), str):
        raise ValueError("The model must return a reason field of type string.")
    return result["label"], result["reason"]


def calculate_metrics(results: list[dict], cases: list[dict]) -> dict:
    # SUPPORTED is the positive class and NOT_SUPPORTED is the negative class.
    tp = tn = fp = fn = 0
    for row in results:
        prediction = row["prediction"]
        if prediction is None:
            continue
        if row["label"] == "SUPPORTED":
            tp += prediction == "SUPPORTED"
            fn += prediction == "NOT_SUPPORTED"
        else:
            tn += prediction == "NOT_SUPPORTED"
            fp += prediction == "SUPPORTED"

    positives = sum(case["label"] == "SUPPORTED" for case in cases)
    negatives = len(cases) - positives
    errors = sum(row["prediction"] is None for row in results)
    complete = len(results) == len(cases) and errors == 0
    return {
        "total": len(cases),
        "positive_count": positives,
        "negative_count": negatives,
        "attempted": len(results),
        "valid_predictions": tp + tn + fp + fn,
        "errors": errors,
        "complete": complete,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        # Require valid predictions for all cases before calculating full-dataset error rates.
        "false_rejection_rate": fn / positives if complete and positives else None,
        "false_acceptance_rate": fp / negatives if complete and negatives else None,
    }


def main():
    pairs_path = ROOT / PAIRS_FILE
    corpus_path = ROOT / CORPUS_FILE
    cases = load_cases(pairs_path, corpus_path)
    counts = Counter(case["label"] for case in cases)
    print(f"Loaded {len(cases)} cases ({counts['SUPPORTED']} positive, {counts['NOT_SUPPORTED']} negative).")

    if not VALIDATOR_PROMPT.strip():
        print("Set VALIDATOR_PROMPT at the top of the file and specify the JSON label format.", file=sys.stderr)
        return 2

    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    token = os.getenv("HF_TOKEN")
    if not token:
        load_dotenv(ROOT.parent / ".env")
        token = os.getenv("HF_TOKEN")
    if not token:
        print("Set HF_TOKEN in the project directory's .env file or in the environment.", file=sys.stderr)
        return 2
    client = OpenAI(base_url=BASE_URL, api_key=token, timeout=120, max_retries=2)
    started_at = datetime.now(timezone.utc)
    output_dir = ROOT / RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / (
        f"validator_results_{started_at:%Y%m%d_%H%M%S_%f}_UTC_{uuid4().hex[:8]}.json"
    )
    print(f"Writing results to {output_path}")
    results = []
    for case in cases:
        row = {key: case[key] for key in ("index", "claim", "referece", "label", "catagory")}
        row.update(prediction=None, reason=None, correct=None, raw_output=None, error=None)
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=build_messages(case, VALIDATOR_PROMPT),
                response_format={"type": "json_object"},
            )
            choice = completion.choices[0]
            row["raw_output"] = choice.message.content
            if choice.finish_reason != "stop":
                raise ValueError(f"The model did not finish normally ({choice.finish_reason}).")
            if getattr(choice.message, "refusal", None) or not choice.message.content:
                raise ValueError("The model refused the request or returned an empty response.")
            row["prediction"], row["reason"] = parse_prediction(choice.message.content)
            row["correct"] = row["prediction"] == case["label"]
        except Exception as exc:
            # Record only the exception type to keep request details out of the report.
            row["error"] = {"type": type(exc).__name__}
            print(f"Case {case['index']} failed with {type(exc).__name__}. See the report for the raw output.")
        results.append(row)
        report = {
            "started_at": started_at.isoformat(),
            "model": MODEL,
            "base_url": BASE_URL,
            "prompt": VALIDATOR_PROMPT,
            "pairs_file": str(pairs_path.resolve()),
            "corpus_file": str(corpus_path.resolve()),
            "metrics": calculate_metrics(results, cases),
            "results": results,
        }
        # Save after each case to preserve earlier results if a later case fails.
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{case['index']}/{len(cases)}] Prediction={row['prediction']}, human label={row['label']}")
        print(f"reason: {row['reason'] if row['reason'] is not None else 'No valid reason was returned for this failed case.'}")

    metrics = report["metrics"]
    print(f"\nTP={metrics['TP']} TN={metrics['TN']} FP={metrics['FP']} FN={metrics['FN']}")
    if metrics["complete"]:
        print(f"False rejection rate (FN / positives) = {metrics['FN']}/{metrics['positive_count']} = {metrics['false_rejection_rate']:.2%}")
        print(f"False acceptance rate (FP / negatives) = {metrics['FP']}/{metrics['negative_count']} = {metrics['false_acceptance_rate']:.2%}")
    else:
        print(f"{metrics['errors']} cases failed. Full-dataset error rates require valid predictions for all 28 cases.")
    print(f"See the detailed report at {output_path}")
    return 0 if metrics["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
