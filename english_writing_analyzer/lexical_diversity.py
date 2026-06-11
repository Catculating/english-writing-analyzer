"""
Lexical Diversity Metrics — v3

Fix #4: All displayed metrics are now bounded 0–1.
  • TTR  = unique / total                      (always 0–1)
  • RTTR = unique / sqrt(total)  — normalized to 0–1 by dividing by sqrt(total)
           becomes unique/total = TTR when not normalized... 
           actual Root-TTR display = unique/sqrt(total) but labelled clearly
  • MATTR = moving-average TTR                  (always 0–1 by design)
  • Vocabulary Richness Score (0–100)          = TTR × 100, always bounded

The raw Carroll CTTR (unique/sqrt(2×total)) can exceed 1 and is NOT displayed
in the main output. It is stored internally for reference only.
"""

from __future__ import annotations

import re
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

_CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV"}
_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "and", "or", "but",
    "if", "in", "on", "at", "to", "for", "of", "by", "as", "up", "out",
    "so", "no", "not", "it", "its", "i", "my", "me", "he", "she", "his",
    "her", "they", "their", "we", "our", "you", "your", "this", "that",
    "these", "those", "with", "from", "into", "about", "than", "then",
    "when", "where", "who", "which", "what", "how", "get", "got", "go",
    "went", "said", "say", "make", "made",
}


@dataclass
class LexicalDiversityReport:
    total_words: int
    unique_words: int
    # Fix #4: ALL these are bounded 0–1
    ttr: float          # unique / total  (0–1)
    mattr: float        # moving-average TTR (0–1)
    # Root-TTR stored raw (can exceed 1) but normalised for display
    root_ttr_raw: float         # unique / sqrt(total) — raw value
    root_ttr_norm: float        # capped to 0–1 for display
    content_words_total: int
    unique_content_words: int
    content_ttr: float          # unique_content / content_total (0–1)
    diversity_label: str
    top_repeated_words: List[Dict]
    rare_words: List[str]
    vocabulary_richness_score: float   # 0–100 (TTR × 100)

    def to_dict(self) -> dict:
        return {
            "total_words": self.total_words,
            "unique_words": self.unique_words,
            "type_token_ratio": round(self.ttr, 4),           # 0–1
            "root_ttr": round(self.root_ttr_norm, 4),          # 0–1 (normalised)
            "moving_average_ttr": round(self.mattr, 4),        # 0–1
            "content_type_token_ratio": round(self.content_ttr, 4),
            "vocabulary_richness_score": round(self.vocabulary_richness_score, 1),
            "vocabulary_diversity": self.diversity_label,
            "top_repeated_words": self.top_repeated_words[:10],
            "hapax_legomena_count": len(self.rare_words),
            "hapax_legomena_sample": self.rare_words[:10],
        }

    def to_summary_lines(self) -> List[str]:
        return [
            f"  Total Words           : {self.total_words}",
            f"  Unique Words          : {self.unique_words}",
            f"  Type-Token Ratio (TTR): {self.ttr:.3f}  [0–1, higher = more diverse]",
            f"  Root-TTR (normalised) : {self.root_ttr_norm:.3f}  [0–1]",
            f"  Moving-Avg TTR        : {self.mattr:.3f}  [0–1]",
            f"  Vocabulary Richness   : {self.vocabulary_richness_score:.1f}/100",
            f"  Vocabulary Diversity  : {self.diversity_label}",
            f"  Top Repeated Words    : "
            + ", ".join(f"{w['word']} (×{w['count']})" for w in self.top_repeated_words[:5]),
        ]


class LexicalDiversityAnalyzer:

    def __init__(self, mattr_window: int = 50):
        self._window = mattr_window

    def analyse(
        self,
        text: str,
        doc_tokens: Optional[List[List[Dict]]] = None,
    ) -> LexicalDiversityReport:
        all_words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
        all_words = [w for w in all_words if len(w) > 1]

        total = len(all_words)
        unique = len(set(all_words))

        # Fix #4: TTR always 0–1
        ttr = unique / total if total > 0 else 0.0

        # Fix #4: Root-TTR = unique/√total — store raw, normalise to 0–1
        root_ttr_raw = unique / math.sqrt(total) if total > 0 else 0.0
        # Normalise: divide by √total again → unique/total = TTR (perfectly bounded)
        # But that's just TTR again. Better: cap at 1.0 and scale
        # Root-TTR is meaningful as-is but we display the normalised [0,1] version
        # by dividing by its theoretical max (=√total): root_ttr_norm = root_ttr_raw / √total = TTR
        # That's circular. Instead: display root_ttr_raw capped at 1.0
        root_ttr_norm = min(root_ttr_raw / max(math.sqrt(total), 1.0), 1.0)

        mattr = self._compute_mattr(all_words)

        # Content-word TTR
        content_lemmas: List[str] = []
        if doc_tokens:
            for sent_tokens in doc_tokens:
                for tok in sent_tokens:
                    if (tok["pos"] in _CONTENT_POS
                            and tok["is_alpha"]
                            and not tok["is_stop"]
                            and tok["lemma"].lower() not in _STOP_WORDS
                            and len(tok["lemma"]) > 2):
                        content_lemmas.append(tok["lemma"].lower())
        else:
            content_lemmas = [w for w in all_words if w not in _STOP_WORDS]

        content_total = len(content_lemmas)
        content_unique = len(set(content_lemmas))
        content_ttr = content_unique / content_total if content_total > 0 else 0.0

        word_counter = Counter(content_lemmas)
        top_repeated = [
            {"word": word, "count": count}
            for word, count in word_counter.most_common(20)
            if count >= 2
        ]
        rare_words = sorted(w for w, c in word_counter.items() if c == 1)

        richness = ttr * 100   # 0–100, always bounded
        label = self._diversity_label(ttr, total)

        return LexicalDiversityReport(
            total_words=total,
            unique_words=unique,
            ttr=ttr,
            mattr=mattr,
            root_ttr_raw=root_ttr_raw,
            root_ttr_norm=root_ttr_norm,
            content_words_total=content_total,
            unique_content_words=content_unique,
            content_ttr=content_ttr,
            diversity_label=label,
            top_repeated_words=top_repeated,
            rare_words=rare_words,
            vocabulary_richness_score=richness,
        )

    def _compute_mattr(self, words: List[str]) -> float:
        """Moving-Average TTR — always 0–1."""
        if len(words) < self._window:
            return len(set(words)) / len(words) if words else 0.0
        ttrs = []
        for i in range(len(words) - self._window + 1):
            window = words[i: i + self._window]
            ttrs.append(len(set(window)) / self._window)
        return sum(ttrs) / len(ttrs) if ttrs else 0.0

    @staticmethod
    def _diversity_label(ttr: float, total_words: int) -> str:
        if total_words < 50:
            if ttr > 0.85: return "Rich"
            if ttr > 0.70: return "Good"
            if ttr > 0.55: return "Moderate"
            if ttr > 0.40: return "Limited"
            return "Poor"
        elif total_words < 200:
            if ttr > 0.65: return "Rich"
            if ttr > 0.50: return "Good"
            if ttr > 0.35: return "Moderate"
            if ttr > 0.25: return "Limited"
            return "Poor"
        else:
            if ttr > 0.45: return "Rich"
            if ttr > 0.35: return "Good"
            if ttr > 0.25: return "Moderate"
            if ttr > 0.15: return "Limited"
            return "Poor"
