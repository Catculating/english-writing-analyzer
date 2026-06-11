"""
Spelling Error Detection Module — v2

Fix #1: Proper contraction handling.
  - Contractions like didn't, don't, I'm, it's, they're are treated as
    single tokens and never flagged as misspellings.
  - Apostrophes preserved; possessives stripped of 's before checking.
"""

from typing import List, Dict, Optional
import logging
import re

from .models import SpellingIssue

logger = logging.getLogger(__name__)

CUSTOM_WHITELIST = {
    "okay", "yeah", "gonna", "wanna", "gotta", "kinda", "sorta",
    "covid", "email", "online", "app", "blog", "podcast", "wifi",
    "alright", "selfie", "hashtag", "texted", "texting",
}

# All standard English contractions (straight + curly apostrophe)
_CONTRACTIONS: set = {
    "didn't","don't","doesn't","won't","can't","couldn't","wouldn't","shouldn't",
    "wasn't","weren't","haven't","hasn't","hadn't","isn't","aren't","mustn't",
    "needn't","mightn't","shan't","ain't",
    "i'm","i've","i'll","i'd","you're","you've","you'll","you'd",
    "he's","he'll","he'd","she's","she'll","she'd","it's","it'll","it'd",
    "we're","we've","we'll","we'd","they're","they've","they'll","they'd",
    "that's","that'll","there's","here's","what's","who's","let's",
    "could've","would've","should've","might've","must've","o'clock",
    # curly apostrophe variants
    "didn\u2019t","don\u2019t","doesn\u2019t","won\u2019t","can\u2019t",
    "couldn\u2019t","wouldn\u2019t","shouldn\u2019t","wasn\u2019t","weren\u2019t",
    "haven\u2019t","hasn\u2019t","hadn\u2019t","isn\u2019t","aren\u2019t",
    "i\u2019m","i\u2019ve","i\u2019ll","i\u2019d","you\u2019re","you\u2019ve",
    "you\u2019ll","you\u2019d","he\u2019s","she\u2019s","it\u2019s","we\u2019re",
    "we\u2019ve","we\u2019ll","we\u2019d","they\u2019re","they\u2019ve",
    "they\u2019ll","they\u2019d","that\u2019s","there\u2019s","let\u2019s",
    "could\u2019ve","would\u2019ve","should\u2019ve","ain\u2019t","o\u2019clock",
}


class SpellChecker:
    """
    Detects spelling mistakes using pyspellchecker.

    v2 improvements:
      * Contractions kept as single tokens, never flagged.
      * Possessives (John's) handled by stripping suffix.
      * Tokeniser regex respects apostrophes.
    """

    def __init__(self, language: str = "en", distance: int = 2):
        try:
            from spellchecker import SpellChecker as _SC
            self._checker = _SC(language=language, distance=distance)
            self._checker.word_frequency.load_words(CUSTOM_WHITELIST)
            logger.info("SpellChecker v2 initialised.")
        except ImportError:
            logger.error("pyspellchecker not installed. Run: pip install pyspellchecker")
            raise

        # Keeps contractions whole (won't split didn't into didn and t)
        self._token_re = re.compile(r"\b[a-zA-Z]+(?:['\u2019][a-zA-Z]+)?\b")

    def check(
        self,
        sentences: List[str],
        doc_tokens: Optional[List[List[Dict]]] = None,
    ) -> List[SpellingIssue]:
        issues: List[SpellingIssue] = []

        for sent_idx, sentence in enumerate(sentences):
            proper_nouns: set = set()
            if doc_tokens and sent_idx < len(doc_tokens):
                for tok in doc_tokens[sent_idx]:
                    if tok["pos"] in ("PROPN", "NUM") or not tok["is_alpha"]:
                        proper_nouns.add(tok["text"].lower())

            candidates = self._extract_checkable_words(sentence, proper_nouns)
            if not candidates:
                continue

            misspelled = self._checker.unknown(candidates)

            for word in misspelled:
                suggestions = self._get_suggestions(word)
                if not suggestions:
                    continue

                pattern = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
                match = pattern.search(sentence)
                offset = match.start() if match else -1

                issues.append(SpellingIssue(
                    misspelled_word=word,
                    suggestions=suggestions,
                    sentence_index=sent_idx,
                    char_offset=offset,
                ))

        return issues

    def _extract_checkable_words(self, sentence: str, proper_nouns: set) -> List[str]:
        tokens = self._token_re.findall(sentence)
        checkable = []
        for tok in tokens:
            lower = tok.lower()
            if lower in _CONTRACTIONS:
                continue
            if lower.endswith("'s") or lower.endswith("\u2019s"):
                base = lower[:-2]
                if base and base not in proper_nouns and len(base) > 1:
                    checkable.append(base)
                continue
            if lower in proper_nouns:
                continue
            if len(lower) <= 1:
                continue
            checkable.append(lower)
        return checkable

    def _get_suggestions(self, word: str) -> List[str]:
        candidates = self._checker.candidates(word) or set()
        ranked = sorted(
            candidates,
            key=lambda w: self._checker.word_frequency[w],
            reverse=True,
        )
        return [s for s in ranked if s.lower() != word.lower()][:5]
