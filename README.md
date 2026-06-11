# English Writing Analyzer

An NLP-based English writing analysis system that detects linguistic flaws and quality issues using machine learning and natural language processing techniques.

---

## Features

| Analysis Stage | Engine | Issues Detected |
|---|---|---|
| **Spelling** | pyspellchecker (Levenshtein) | Misspelled words + suggestions |
| **Grammar Detection** | LanguageTool + spaCy rules | Subject-verb agreement, tense, articles, plurals, prepositions |
| **Grammar Correction** | T5 transformer (optional) | Corrected sentence versions |
| **Vocabulary** | Heuristic lookup | Repetition, weak words, bad collocations |
| **Sentence Structure** | spaCy dep-parse | Fragments, run-ons, missing subject/verb |
| **Fluency** | GPT-2 perplexity (optional) | Unnatural / awkward phrasing |
| **Readability** | textstat | Flesch, Kincaid, Gunning Fog, SMOG, ARI |

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run the example

```bash
python example.py
```

### 3. Use the API

```python
from english_writing_analyzer import AnalysisPipeline

# ── Lightweight mode (no transformer models, faster) ─────────────────────────
pipeline = AnalysisPipeline(
    grammar_correction_model=None,
    fluency_model=None,
)

# ── Full mode (downloads ~1.5 GB of models on first run) ─────────────────────
pipeline = AnalysisPipeline(
    grammar_correction_model="vennify/t5-base-grammar-correction",
    fluency_model="gpt2",
)

text = "Yesterday I go to market and buyed some fruits. The peoples was friendly."

# Pretty-print report to console
report = pipeline.analyse_and_print(text)

# Or get a structured dict (JSON-serialisable)
import json
data = report.to_dict()
print(json.dumps(data, indent=2))
```

---

## Example Output

```
======================================================================
  ENGLISH WRITING ANALYZER — ANALYSIS REPORT
======================================================================

INPUT TEXT:
  Yesterday I go to market and buyed some fruits.

SENTENCES DETECTED: 1
TOTAL ISSUES FOUND: 4

──────────────────────────────────────────────────────────────────────
  SPELLING ISSUES (1)
──────────────────────────────────────────────────────────────────────

  1. Misspelled Word  : "buyed"
     Suggestions     : bought, burned, buzzed
     In Sentence #1

──────────────────────────────────────────────────────────────────────
  GRAMMAR ISSUES (2)
──────────────────────────────────────────────────────────────────────

  1. Error Type       : Verb Tense Error
     Incorrect Text   : "go"
     Suggestion       : "<past tense of 'go'>"
     Explanation      : The sentence contains a past-time marker, but "go" is
                        present tense. Use the past tense of 'go'.
     In Sentence #1

  2. Error Type       : Missing Article
     Incorrect Text   : "market"
     Suggestion       : "the market / a market"
     Explanation      : The noun "market" may need an article before it.
     In Sentence #1

──────────────────────────────────────────────────────────────────────
  READABILITY METRICS
──────────────────────────────────────────────────────────────────────
  Flesch Reading Ease       : 73.42 (Fairly Easy (7th grade))
  Flesch-Kincaid Grade      : 5.1
  Gunning Fog Index         : 6.8
  ...
```

---

## Pipeline Architecture

```
Input Text
    │
    ▼
┌─────────────────────────────┐
│  1. TextPreprocessor        │  spaCy: segmentation, POS, dep-parse
└──────────────┬──────────────┘
               │ sentences + token dicts
       ┌───────┼────────────────────────────┐
       ▼       ▼                            ▼
┌──────────┐ ┌────────────┐         ┌──────────────┐
│ Spelling │ │  Grammar   │         │  Readability │
│ Checker  │ │  Detector  │         │  Analyzer    │
└──────────┘ └────────────┘         └──────────────┘
       │           │
       │    ┌──────┴────────────────────┐
       │    ▼                           ▼
       │ ┌──────────────┐  ┌────────────────────────┐
       │ │  Grammar     │  │  Vocabulary Analyzer   │
       │ │  Corrector   │  │  Sentence Structure    │
       │ │  (optional)  │  │  Fluency Analyzer      │
       │ └──────────────┘  └────────────────────────┘
       │
       ▼
   AnalysisReport (structured dict / pretty-print)
```

---

## Module Reference

| Module | Class | Purpose |
|---|---|---|
| `pipeline.py` | `AnalysisPipeline` | Main orchestrator |
| `preprocessor.py` | `TextPreprocessor` | spaCy NLP preprocessing |
| `spell_checker.py` | `SpellChecker` | Spelling error detection |
| `grammar_detector.py` | `GrammarDetector` | Grammar error detection |
| `grammar_corrector.py` | `GrammarCorrector` | T5-based GEC correction |
| `vocabulary_analyzer.py` | `VocabularyAnalyzer` | Vocabulary quality analysis |
| `sentence_analyzer.py` | `SentenceStructureAnalyzer` | Structure / fragment detection |
| `fluency_analyzer.py` | `FluencyAnalyzer` | GPT-2 perplexity scoring |
| `readability_analyzer.py` | `ReadabilityAnalyzer` | Standard readability metrics |
| `models.py` | — | Dataclasses for all result types |

---

## Configuration

```python
pipeline = AnalysisPipeline(
    spacy_model="en_core_web_sm",          # or en_core_web_lg / en_core_web_trf
    grammar_correction_model="vennify/t5-base-grammar-correction",
    fluency_model="gpt2",
    language="en-US",                      # or "en-GB"
    perplexity_threshold=150.0,            # lower = stricter fluency check
    verbose=False,
)

> **Note:** some older `transformers` releases (pre‑4.30) do not recognise
> the `text2text-generation` pipeline task. If you see
> ``Unknown task text2text-generation`` in the log, upgrade `transformers`
> or the pipeline will automatically fall back to `text-generation`.
```

---

## Hardware Requirements

| Mode | RAM | Disk |
|---|---|---|
| Lightweight (no transformers) | ≥ 2 GB | ≥ 500 MB |
| Full (all models) | ≥ 8 GB | ≥ 5 GB |

GPU (CUDA) is automatically used when available — reduces inference latency for the transformer steps.

---

## Recommended Datasets for Fine-tuning

If you wish to fine-tune the transformer components on GEC data:

- **CoNLL-2014** Grammatical Error Correction dataset
- **JFLEG** dataset
- **Lang-8** Learner Corpus
- **BEA-2019** Shared Task dataset

---

## License

MIT
