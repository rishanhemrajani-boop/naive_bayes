#!/usr/bin/env python3
"""Train a course-style multinomial Naive Bayes classifier for election-discourse labels.

The model uses a bag-of-words representation, class priors, conditional word
probabilities with add-alpha smoothing, and log-probability scores. Unknown
validation/test words are ignored, following the course Naive Bayes slides.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


LABELS = [
    "candidate_party_character",
    "policy_issue",
    "campaign_horse_race",
    "election_process_integrity",
]
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Labeled-splits CSV.")
    parser.add_argument(
        "--split_column",
        choices=["split_time", "split_random"],
        default="split_time",
        help="Use split_time for the primary chronological experiment.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Add-alpha smoothing value. Choose it from validation performance.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/naive_bayes"),
        help="Directory for metrics and predictions.",
    )
    parser.add_argument(
        "--exclude_review",
        action="store_true",
        help="Exclude needs_human_review=yes rows for a clearly labeled sensitivity analysis only.",
    )
    args = parser.parse_args()
    if args.alpha <= 0:
        parser.error("--alpha must be greater than 0")
    return args


def tokenize(text: str) -> list[str]:
    """Match the MLP preprocessing: remove normalized handles/URLs and retain contractions."""
    cleaned = text.lower().replace("<user>", " ").replace("<url>", " ")
    return TOKEN_PATTERN.findall(cleaned)


def read_rows(path: Path, split_column: str, exclude_review: bool) -> dict[str, list[dict[str, str]]]:
    required = {"uid", "tweet_id", "date", "text_normalized", "label", split_column}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        rows = list(reader)

    partitions = {split: [] for split in ("train", "val", "test")}
    for row in rows:
        if row["label"] not in LABELS:
            continue
        if exclude_review and row.get("needs_human_review", "no") == "yes":
            continue
        split = row[split_column]
        if split not in partitions:
            raise ValueError(f"Unexpected split value {split!r} for uid={row['uid']}")
        partitions[split].append(row)

    if any(not rows_for_split for rows_for_split in partitions.values()):
        sizes = {split: len(rows_for_split) for split, rows_for_split in partitions.items()}
        raise ValueError(f"At least one split is empty after filtering: {sizes}")
    return partitions


class MultinomialNaiveBayes:
    """Multinomial NB implemented from counts, not through an external ML library."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self.vocabulary: set[str] = set()
        self.document_counts: Counter[str] = Counter()
        self.word_counts: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
        self.total_words: Counter[str] = Counter()
        self.log_priors: dict[str, float] = {}
        self.log_denominators: dict[str, float] = {}

    def fit(self, rows: list[dict[str, str]]) -> None:
        for row in rows:
            label = row["label"]
            tokens = tokenize(row["text_normalized"])
            self.document_counts[label] += 1
            self.word_counts[label].update(tokens)
            self.total_words[label] += len(tokens)
            self.vocabulary.update(tokens)

        vocabulary_size = len(self.vocabulary)
        total_documents = len(rows)
        for label in LABELS:
            if self.document_counts[label] == 0:
                raise ValueError(f"Training split has no examples of {label}")
            self.log_priors[label] = math.log(self.document_counts[label] / total_documents)
            denominator = self.total_words[label] + self.alpha * vocabulary_size
            self.log_denominators[label] = math.log(denominator)

    def score_tokens(self, tokens: Iterable[str]) -> dict[str, float]:
        known_token_counts = Counter(token for token in tokens if token in self.vocabulary)
        scores = {}
        for label in LABELS:
            score = self.log_priors[label]
            for token, count in known_token_counts.items():
                log_likelihood = math.log(self.word_counts[label][token] + self.alpha) - self.log_denominators[label]
                score += count * log_likelihood
            scores[label] = score
        return scores

    def predict(self, text: str) -> tuple[str, float, dict[str, float]]:
        scores = self.score_tokens(tokenize(text))
        predicted_label = max(scores, key=scores.get)
        # Convert log scores to a stable posterior-like normalized confidence for inspection.
        largest_score = max(scores.values())
        shifted = {label: math.exp(score - largest_score) for label, score in scores.items()}
        total = sum(shifted.values())
        probabilities = {label: value / total for label, value in shifted.items()}
        return predicted_label, probabilities[predicted_label], probabilities


def metric_summary(true_labels: Iterable[str], predicted_labels: Iterable[str]) -> dict[str, object]:
    true_list = list(true_labels)
    predicted_list = list(predicted_labels)
    confusion = {true: {predicted: 0 for predicted in LABELS} for true in LABELS}
    for true, predicted in zip(true_list, predicted_list):
        confusion[true][predicted] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values = []
    for label in LABELS:
        true_positive = confusion[label][label]
        false_positive = sum(confusion[other][label] for other in LABELS if other != label)
        false_negative = sum(confusion[label][other] for other in LABELS if other != label)
        support = sum(confusion[label].values())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        f1_values.append(f1)

    return {
        "accuracy": sum(true == predicted for true, predicted in zip(true_list, predicted_list)) / len(true_list),
        "macro_f1": sum(f1_values) / len(f1_values),
        "per_class": per_class,
        "confusion_matrix": [[confusion[true][predicted] for predicted in LABELS] for true in LABELS],
    }


def evaluate(model: MultinomialNaiveBayes, rows: list[dict[str, str]]) -> tuple[dict[str, object], list[dict[str, object]]]:
    predictions: list[dict[str, object]] = []
    total_tokens = 0
    known_tokens = 0
    for row in rows:
        tokens = tokenize(row["text_normalized"])
        known_tokens += sum(token in model.vocabulary for token in tokens)
        total_tokens += len(tokens)
        predicted, confidence, probabilities = model.predict(row["text_normalized"])
        predictions.append(
            {
                "uid": row["uid"],
                "tweet_id": row["tweet_id"],
                "date": row["date"],
                "true_label": row["label"],
                "predicted_label": predicted,
                "prediction_confidence": confidence,
                "correct": "yes" if predicted == row["label"] else "no",
                "needs_human_review": row.get("needs_human_review", ""),
                "probabilities": probabilities,
            }
        )

    metrics = metric_summary(
        (prediction["true_label"] for prediction in predictions),
        (prediction["predicted_label"] for prediction in predictions),
    )
    metrics["known_token_coverage"] = known_tokens / total_tokens if total_tokens else 0.0
    metrics["ignored_unknown_token_rate"] = 1.0 - metrics["known_token_coverage"]
    return metrics, predictions


def write_predictions(predictions: list[dict[str, object]], destination: Path) -> None:
    fields = [
        "uid",
        "tweet_id",
        "date",
        "true_label",
        "predicted_label",
        "prediction_confidence",
        "correct",
        "needs_human_review",
    ]
    with destination.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for prediction in predictions:
            row = {field: prediction[field] for field in fields}
            row["prediction_confidence"] = f"{float(row['prediction_confidence']):.6f}"
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    partitions = read_rows(args.data, args.split_column, args.exclude_review)
    model = MultinomialNaiveBayes(alpha=args.alpha)
    model.fit(partitions["train"])

    results = {}
    all_predictions = {}
    for split in ("train", "val", "test"):
        results[split], all_predictions[split] = evaluate(model, partitions[split])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(all_predictions["val"], args.output_dir / "validation_predictions.csv")
    write_predictions(all_predictions["test"], args.output_dir / "test_predictions.csv")

    summary = {
        "model": "multinomial Naive Bayes bag-of-words",
        "labels": LABELS,
        "data": str(args.data.resolve()),
        "split_column": args.split_column,
        "alpha": args.alpha,
        "exclude_review": args.exclude_review,
        "vocabulary_size": len(model.vocabulary),
        "training_document_counts": dict(model.document_counts),
        "training_token_counts": dict(model.total_words),
        "method": {
            "document_representation": "bag of words",
            "class_prior": "P(class) estimated from training-document frequency",
            "likelihood": "add-alpha smoothed P(word | class) from training token counts",
            "decision_rule": "argmax class of log P(class) + sum token-count * log P(word | class)",
            "unknown_test_words": "ignored",
        },
        "metrics": results,
    }
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)

    print(f"Vocabulary size: {len(model.vocabulary)}")
    print(f"Alpha: {args.alpha}")
    print("\nValidation metrics")
    print(json.dumps(results["val"], indent=2))
    print("\nTest metrics")
    print(json.dumps(results["test"], indent=2))
    print(f"\nSaved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
