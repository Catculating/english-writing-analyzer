"""
Evaluate F0.5 Score on CoNLL-2014 Test Set

This script downloads the CoNLL-2014 shared task test data,
runs the grammar detector on each sentence, and computes
F0.5 score for error detection (precision-biased F-beta).

Requirements:
- pip install requests
- CoNLL-2014 data (auto-downloaded)
"""

import os
import requests
import zipfile
from typing import List, Tuple, Set
from english_writing_analyzer import AnalysisPipeline

# CoNLL-2014 test data URL (tar.gz format)
CONLL_URL = "https://www.comp.nus.edu.sg/~nlp/conll14st/conll14st-test-data.tar.gz"
DATA_DIR = "conll14_data"
M2_FILE = os.path.join(DATA_DIR, "conll14st-test-data", "noalt", "official-2014.combined.m2")

def download_conll_data():
    """Download and extract CoNLL-2014 test data."""
    if os.path.exists(M2_FILE):
        print("CoNLL data already exists.")
        return

    print("Downloading CoNLL-2014 test data...")
    response = requests.get(CONLL_URL)
    tar_path = "conll14.tar.gz"
    with open(tar_path, "wb") as f:
        f.write(response.content)

    import tarfile
    with tarfile.open(tar_path, "r:gz") as tar_ref:
        tar_ref.extractall(DATA_DIR)

    os.remove(tar_path)
    print("Downloaded and extracted.")

def parse_m2_file(m2_file: str) -> List[Tuple[str, List[Tuple[int, int, str]]]]:
    """Parse M2 file to get sentences and gold error spans with error types."""
    sentences = []
    with open(m2_file, "r", encoding="utf-8") as f:
        current_sentence = ""
        gold_spans = []
        for line in f:
            line = line.strip()
            if line.startswith("S "):
                if current_sentence:
                    sentences.append((current_sentence, gold_spans))
                current_sentence = line[2:]
                gold_spans = []
            elif line.startswith("A "):
                # Parse edit: A start end|||error_type|||correction
                parts = line.split("|||")
                if len(parts) >= 3:
                    span_str = parts[0].split()[1:3]  # start end
                    start, end = int(span_str[0]), int(span_str[1])
                    error_type = parts[1]
                    gold_spans.append((start, end, error_type))
        if current_sentence:
            sentences.append((current_sentence, gold_spans))
    return sentences

def map_conll_error_type(error_type: str) -> str:
    """Map CoNLL error type to our category."""
    # CoNLL-2014 error type codes to categories
    mapping = {
        "ArtOrDet": "article",  # Article or determiner
        "SVA": "agreement",     # Subject-verb agreement
        "Vt": "tense",          # Verb tense
        "Vm": "tense",          # Verb modal
        "Vform": "tense",       # Verb form
        "Nn": "plural",         # Noun number (singular/plural)
        "Pref": "preposition",  # Preposition form
        "Prep": "preposition",  # Preposition
        "Rloc-": "preposition", # Relative clause location (preposition related)
        "Trans": "tense",       # Transitive verb (tense related)
        "WOinc": "agreement",   # Word order including
        "WOadv": "agreement",   # Word order adverb
        "Srun": "agreement",    # Sentence run-on
        "Sfrag": "agreement",   # Sentence fragment
        "Spar": "agreement",    # Sentence parallelism
        "Smod": "agreement",    # Sentence modification
        "Ssub": "agreement",    # Sentence subordination
        "Wa": "agreement",      # Word addition
        "Wci": "agreement",     # Word choice incorrect
        "Wform": "agreement",   # Word form
        "Wtone": "agreement",   # Word tone
        "Um": "other",          # Unclear meaning
        "V0": "tense",          # Verb zero
        "Npos": "plural",       # Noun possessive
        "Pform": "preposition", # Preposition form
        "Mec": "other",         # Mechanics
        "Others": "other",      # Other
        "noop": "other",        # No operation
    }
    return mapping.get(error_type, "other")

def map_pred_error_type(error_type: str) -> str:
    """Map predicted error type to category."""
    lower = error_type.lower()
    if "article" in lower:
        return "article"
    elif "tense" in lower:
        return "tense"
    elif "agreement" in lower:
        return "agreement"
    elif "plural" in lower:
        return "plural"
    elif "preposition" in lower:
        return "preposition"
    else:
        return "other"

def get_predicted_spans(pipeline: AnalysisPipeline, sentence: str) -> Set[Tuple[int, int]]:
    """Run pipeline and extract predicted error spans from grammar issues, filtered to specific categories."""
    report = pipeline.analyse(sentence)
    spans = set()
    # Filter to only grammar categories: TENSE, ARTICLE, AGREEMENT, PLURAL, PREPOSITION
    allowed_keywords = ["tense", "article", "agreement", "plural", "preposition"]
    for issue in report.grammar_issues:
        if any(keyword in issue.error_type.lower() for keyword in allowed_keywords):
            spans.add((issue.offset, issue.offset + issue.length))
    # Also include subject-verb agreement issues
    for issue in report.subject_verb_issues:
        if "agreement" in "agreement":  # always include since it's agreement
            offset = sentence.find(issue.verb_text)
            if offset != -1:
                spans.add((offset, offset + len(issue.verb_text)))
    return spans

def compute_f05(tp: int, fp: int, fn: int) -> float:
    """Compute F0.5 score."""
    if tp + fp == 0:
        precision = 0.0
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = 0.0
    else:
        recall = tp / (tp + fn)
    if precision + recall == 0:
        return 0.0
    beta = 0.5
    return (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)

def export_to_m2(sentences: List[Tuple[str, List]], predictions: List[Set[Tuple]], output_file: str):
    """Export predictions in M2 format."""
    with open(output_file, "w", encoding="utf-8") as f:
        for sentence, pred_spans in zip([s[0] for s in sentences], predictions):
            f.write(f"S {sentence}\n")
            for start, end in pred_spans:
                error_text = sentence[start:end]
                f.write(f"A {start} {end}|||grammar|||{error_text}|||REQUIRED|||-NONE-\n")
            f.write("\n")
    print(f"M2 format output saved to {output_file}")

def main():
    download_conll_data()
    sentences = parse_m2_file(M2_FILE)

    # Initialize pipeline (grammar detection only, no correction/fluency for speed)
    pipeline = AnalysisPipeline(
        grammar_correction_model=None,
        fluency_model=None,
        verbose=False
    )

    tp = fp = fn = 0
    total_sentences = len(sentences)
    print(f"Evaluating on {total_sentences} sentences...")

    allowed_categories = {"tense", "article", "agreement", "plural", "preposition"}
    gold_category_counts = {}
    pred_category_counts = {}
    unique_gold_error_types = set()
    unique_pred_error_types = set()
    all_predictions = []

    for i, (sentence, gold_spans_with_types) in enumerate(sentences):
        if i % 100 == 0:
            print(f"Processed {i}/{total_sentences} sentences...")

        # Filter gold spans to allowed categories
        gold_spans = []
        for start, end, error_type in gold_spans_with_types:
            unique_gold_error_types.add(error_type)
            category = map_conll_error_type(error_type)
            if category in allowed_categories:
                gold_spans.append((start, end))
                gold_category_counts[category] = gold_category_counts.get(category, 0) + 1

        pred_spans = get_predicted_spans(pipeline, sentence)
        all_predictions.append(pred_spans)
        
        # Count predicted categories
        report = pipeline.analyse(sentence)
        for issue in report.grammar_issues:
            unique_pred_error_types.add(issue.error_type)
            category = map_pred_error_type(issue.error_type)
            if category in allowed_categories:
                pred_category_counts[category] = pred_category_counts.get(category, 0) + 1
        for issue in report.subject_verb_issues:
            unique_pred_error_types.add("Subject-Verb Agreement")
            category = "agreement"
            if category in allowed_categories:
                pred_category_counts[category] = pred_category_counts.get(category, 0) + 1

        matches = []
        for gold_start, gold_end in gold_spans:
            for pred_start, pred_end in pred_spans:
                # Check for overlap
                if max(gold_start, pred_start) < min(gold_end, pred_end):
                    overlap = min(gold_end, pred_end) - max(gold_start, pred_start)
                    gold_len = gold_end - gold_start
                    pred_len = pred_end - pred_start
                    # Require at least 10% overlap with the smaller span
                    min_len = min(gold_len, pred_len)
                    if min_len > 0 and overlap >= 0.1 * min_len:
                        matches.append((gold_start, gold_end))
                        break  # One gold span can match at most one pred span

        tp += len(matches)
        fp += len(pred_spans) - len(matches)
        fn += len(gold_spans) - len(matches)

        if matches:
            print(f"Sentence {i}: '{sentence}'")
            print(f"  Matches: {matches}")
            print(f"  Gold spans: {gold_spans}")
            print(f"  Pred spans: {pred_spans}")

    # Export to M2 format
    export_to_m2(sentences, all_predictions, "predictions.m2")

    print("Gold category counts:", gold_category_counts)
    print("Predicted category counts:", pred_category_counts)
    print("Unique gold error types:", sorted(unique_gold_error_types))
    print("Unique pred error types:", sorted(unique_pred_error_types))

    f05 = compute_f05(tp, fp, fn)
    precision = tp / (tp + fp) if tp + fp > 0 else 0
    recall = tp / (tp + fn) if tp + fn > 0 else 0

    print("\nResults:")
    print(f"True Positives: {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"F0.5 Score: {f05:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")

if __name__ == "__main__":
    main()