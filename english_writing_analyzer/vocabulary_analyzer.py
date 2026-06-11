"""
Vocabulary Analysis Module — v2

Fix #6: Context-aware vocabulary suggestions using POS tags.
        Verb suggestions now match tense/form of the original word.
        Adjective/adverb suggestions are now tagged accordingly.
"""

from collections import Counter
from typing import List, Dict, Tuple, Optional
import logging

from .models import VocabularyIssue

logger = logging.getLogger(__name__)

# ── POS-aware weak word alternatives ─────────────────────────────────────────
# Structure: lemma → {pos_tag_group: [alternatives]}
# pos groups: "VERB", "ADJ", "ADV", "NOUN", "ANY"
WEAK_WORD_ALTERNATIVES: Dict[str, Dict[str, List[str]]] = {
    "very":     {"ADV":  ["extremely", "highly", "remarkably", "exceptionally", "considerably"]},
    "really":   {"ADV":  ["genuinely", "truly", "significantly", "considerably", "substantially"]},
    "quite":    {"ADV":  ["fairly", "moderately", "notably", "rather"]},
    "a lot":    {"ANY":  ["considerably", "substantially", "greatly", "extensively"]},
    "lots":     {"ANY":  ["numerous", "abundant", "plentiful", "copious"]},
    "many":     {"ADJ":  ["numerous", "countless", "several", "various", "multiple"]},
    "some":     {"DET":  ["several", "various", "certain", "a number of"]},
    "big":      {"ADJ":  ["large", "substantial", "significant", "enormous", "vast"]},
    "small":    {"ADJ":  ["tiny", "minimal", "compact", "diminutive", "negligible"]},
    "good":     {"ADJ":  ["excellent", "superb", "outstanding", "commendable", "favourable"]},
    "bad":      {"ADJ":  ["poor", "inadequate", "substandard", "detrimental", "deficient"]},
    "nice":     {"ADJ":  ["pleasant", "delightful", "agreeable", "charming", "appealing"]},
    "great":    {"ADJ":  ["excellent", "outstanding", "remarkable", "exceptional", "splendid"]},
    "important": {"ADJ": ["crucial", "essential", "significant", "vital", "pivotal"]},
    "interesting": {"ADJ": ["fascinating", "compelling", "intriguing", "captivating", "stimulating"]},
    "happy":    {"ADJ":  ["delighted", "pleased", "elated", "thrilled", "content"]},
    "sad":      {"ADJ":  ["sorrowful", "melancholy", "disheartened", "dejected", "despondent"]},
    "fast":     {"ADJ":  ["rapid", "swift", "speedy", "brisk"],
                 "ADV":  ["rapidly", "swiftly", "speedily", "briskly"]},
    "slow":     {"ADJ":  ["gradual", "unhurried", "leisurely", "sluggish"],
                 "ADV":  ["gradually", "unhurriedly", "leisurely"]},
    "easy":     {"ADJ":  ["straightforward", "effortless", "uncomplicated", "manageable"]},
    "hard":     {"ADJ":  ["challenging", "difficult", "demanding", "arduous", "strenuous"]},
    "pretty":   {"ADJ":  ["attractive", "appealing", "charming", "elegant"],
                 "ADV":  ["fairly", "reasonably", "moderately", "somewhat"]},
    "new":      {"ADJ":  ["novel", "innovative", "modern", "recent", "contemporary"]},
    "old":      {"ADJ":  ["antiquated", "dated", "obsolete", "traditional", "veteran"]},
    # Verbs — Fix #6: provide tense-matched suggestions
    "get":      {"VERB": ["obtain", "acquire", "receive", "secure", "attain"]},
    "got":      {"VERB": ["obtained", "acquired", "received", "secured", "attained"]},
    "go":       {"VERB": ["proceed", "head", "travel", "move", "venture"]},
    "went":     {"VERB": ["travelled", "proceeded", "headed", "journeyed", "ventured"]},
    "goes":     {"VERB": ["proceeds", "heads", "travels", "moves"]},
    "going":    {"VERB": ["proceeding", "heading", "travelling", "moving"]},
    "make":     {"VERB": ["create", "produce", "develop", "establish", "formulate"]},
    "made":     {"VERB": ["created", "produced", "developed", "established", "formulated"]},
    "makes":    {"VERB": ["creates", "produces", "develops", "establishes"]},
    "show":     {"VERB": ["demonstrate", "illustrate", "reveal", "indicate", "exhibit"]},
    "showed":   {"VERB": ["demonstrated", "illustrated", "revealed", "indicated"]},
    "shows":    {"VERB": ["demonstrates", "illustrates", "reveals", "indicates"]},
    "use":      {"VERB": ["utilise", "employ", "apply", "leverage", "implement"]},
    "used":     {"VERB": ["utilised", "employed", "applied", "leveraged", "implemented"]},
    "help":     {"VERB": ["assist", "support", "facilitate", "aid", "enable"]},
    "helped":   {"VERB": ["assisted", "supported", "facilitated", "aided", "enabled"]},
    "need":     {"VERB": ["require", "necessitate", "demand"]},
    "needed":   {"VERB": ["required", "necessitated", "demanded"]},
    "think":    {"VERB": ["believe", "consider", "contemplate", "reflect", "assess"]},
    "thought":  {"VERB": ["believed", "considered", "contemplated", "reflected", "assessed"]},
    "want":     {"VERB": ["desire", "seek", "wish for", "aspire to", "prefer"]},
    "wanted":   {"VERB": ["desired", "sought", "aspired to", "preferred"]},
    "start":    {"VERB": ["initiate", "commence", "launch", "begin", "undertake"]},
    "started":  {"VERB": ["initiated", "commenced", "launched", "began", "undertook"]},
    "end":      {"VERB": ["conclude", "finalise", "terminate", "complete", "cease"]},
    "ended":    {"VERB": ["concluded", "finalised", "terminated", "completed", "ceased"]},
    "change":   {"VERB": ["modify", "alter", "transform", "adjust", "revise"]},
    "changed":  {"VERB": ["modified", "altered", "transformed", "adjusted", "revised"]},
    "said":     {"VERB": ["stated", "mentioned", "noted", "remarked", "asserted"]},
    "say":      {"VERB": ["state", "mention", "note", "remark", "assert"]},
    "talk":     {"VERB": ["discuss", "converse", "communicate", "elaborate"]},
    "talked":   {"VERB": ["discussed", "conversed", "communicated", "elaborated"]},
    "look":     {"VERB": ["examine", "observe", "inspect", "scrutinise", "review"]},
    "looked":   {"VERB": ["examined", "observed", "inspected", "scrutinised"]},
    "walk":     {"VERB": ["stroll", "stride", "wander", "amble", "trek"]},
    "walked":   {"VERB": ["strolled", "strode", "wandered", "ambled", "trekked"]},
    # Nouns
    "thing":    {"NOUN": ["item", "element", "aspect", "factor", "matter"]},
    "things":   {"NOUN": ["items", "elements", "aspects", "factors", "matters"]},
    "problem":  {"NOUN": ["issue", "challenge", "obstacle", "difficulty", "complication"]},
    "problems": {"NOUN": ["issues", "challenges", "obstacles", "difficulties"]},
}

# Collocation fixes
COLLOCATIONAL_FIXES: Dict[str, str] = {
    "do a decision":    "make a decision",
    "do a mistake":     "make a mistake",
    "do a photo":       "take a photo",
    "make a research":  "conduct research",
    "make a travel":    "take a trip",
    "take a decision":  "make a decision",
    "very unique":      "unique",
    "very perfect":     "perfect",
    "very infinite":    "infinite",
    "end result":       "result",
    "future plans":     "plans",
    "past history":     "history",
    "free gift":        "gift",
    "added bonus":      "bonus",
    "I did a decision": "I made a decision",
}

_STOP_POS = {"DET", "ADP", "AUX", "PART", "PUNCT", "SPACE", "CCONJ", "SCONJ", "PRON", "NUM", "PROPN"}


class VocabularyAnalyzer:
    """Analyses vocabulary diversity and quality with POS-aware suggestions (v2)."""

    def __init__(self, repetition_threshold: int = 4, use_wordnet: bool = False):
        self._rep_threshold = repetition_threshold
        self._use_wordnet = use_wordnet

    def analyse(
        self,
        sentences: List[str],
        doc_tokens: List[List[Dict]],
        grammar_flagged_words: Optional[set] = None,
    ) -> List[VocabularyIssue]:
        """
        Fix #11: Accept set of grammar-flagged word surfaces so weak-vocab
        checker skips them (grammar correction takes priority).
        """
        issues: List[VocabularyIssue] = []
        flat_tokens: List[Tuple[Dict, int]] = []
        for sent_idx, sent_tokens in enumerate(doc_tokens):
            for tok in sent_tokens:
                flat_tokens.append((tok, sent_idx))

        issues.extend(self._check_repetition(flat_tokens))
        issues.extend(self._check_weak_vocabulary(flat_tokens, grammar_flagged_words))
        issues.extend(self._check_collocations(sentences))
        return issues

    def _check_repetition(self, flat_tokens: List[Tuple[Dict, int]]) -> List[VocabularyIssue]:
        issues = []
        lemma_count: Counter = Counter()
        lemma_sents: Dict[str, List[int]] = {}
        lemma_surface: Dict[str, str] = {}
        lemma_pos: Dict[str, str] = {}

        for tok, sent_idx in flat_tokens:
            if tok["pos"] in _STOP_POS or not tok["is_alpha"] or tok["is_stop"]:
                continue
            lemma = tok["lemma"].lower()
            if len(lemma) < 3:
                continue
            lemma_count[lemma] += 1
            lemma_sents.setdefault(lemma, [])
            if sent_idx not in lemma_sents[lemma]:
                lemma_sents[lemma].append(sent_idx)
            lemma_surface.setdefault(lemma, tok["text"])
            lemma_pos.setdefault(lemma, tok["pos"])

        for lemma, count in lemma_count.items():
            if count >= self._rep_threshold:
                surface = lemma_surface[lemma]
                pos = lemma_pos.get(lemma, "ANY")
                alternatives = self._get_alternatives(lemma, surface, pos)
                # Fix #14: always try to get real alternatives, never use placeholder
                issues.append(VocabularyIssue(
                    word=surface,
                    frequency=count,
                    alternatives=alternatives,   # may be empty; display layer handles it
                    sentence_indices=lemma_sents[lemma],
                    issue_type="repetition",
                    pos_context=pos,
                ))
        return issues

    def _check_weak_vocabulary(
        self,
        flat_tokens: List[Tuple[Dict, int]],
        grammar_flagged_words: Optional[set] = None,
    ) -> List[VocabularyIssue]:
        """
        Fix #6/#11: POS-aware weak-word detection.
        Fix #11: Skip words already flagged by grammar/tense checker — those need
                 grammar correction first, not synonym suggestions.
        Priority: 1. grammar/tense fix  2. synonym enhancement

        Only flag a weak word if:
          - it appears more than 4 times, OR
          - its density (frequency / total_words) exceeds 0.015
        This avoids penalising common words in short or informal texts.
        """
        issues = []
        skip_words: set = grammar_flagged_words or set()

        # Count total content words for density calculation
        total_words = sum(
            1 for tok, _ in flat_tokens
            if tok["pos"] not in _STOP_POS and tok["is_alpha"] and not tok["is_stop"]
        )
        if total_words == 0:
            total_words = 1  # avoid division by zero

        # Count frequency of each weak-word candidate
        weak_word_freq: Counter = Counter()
        weak_word_info: Dict[str, Tuple[Dict, int]] = {}  # key → (first tok, first sent_idx)
        for tok, sent_idx in flat_tokens:
            lemma = tok["lemma"].lower()
            surface = tok["text"].lower()

            if surface in skip_words or lemma in skip_words:
                continue

            key = surface if surface in WEAK_WORD_ALTERNATIVES else lemma
            if key not in WEAK_WORD_ALTERNATIVES:
                continue

            weak_word_freq[key] += 1
            if key not in weak_word_info:
                weak_word_info[key] = (tok, sent_idx)

        # Only flag if frequency > 4 OR density > 0.015
        for key, freq in weak_word_freq.items():
            density = freq / total_words
            if freq <= 4 and density <= 0.015:
                continue

            tok, sent_idx = weak_word_info[key]
            pos = tok["pos"]
            alternatives = self._get_alternatives(key, tok["text"], pos)
            if alternatives:
                # Collect all sentence indices
                sent_indices = sorted({
                    si for t, si in flat_tokens
                    if (t["text"].lower() == key or t["lemma"].lower() == key)
                    and key in WEAK_WORD_ALTERNATIVES
                })
                issues.append(VocabularyIssue(
                    word=tok["text"],
                    frequency=freq,
                    alternatives=alternatives[:4],
                    sentence_indices=sent_indices or [sent_idx],
                    issue_type="weak_vocabulary",
                    pos_context=pos,
                ))
        return issues

    def _get_alternatives(self, lemma: str, surface: str, pos: str) -> List[str]:
        """
        Fix #6/#14: Return real word alternatives — never placeholder <synonym>.
        Priority:
          1. WEAK_WORD_ALTERNATIVES dict (curated, POS-matched)
          2. WordNet synonyms (if available)
          3. Morphological variants from lemma
        """
        # 1. Check curated dictionary
        key = surface.lower() if surface.lower() in WEAK_WORD_ALTERNATIVES else lemma
        if key in WEAK_WORD_ALTERNATIVES:
            pos_map = WEAK_WORD_ALTERNATIVES[key]
            if pos in pos_map:
                return pos_map[pos]
            if "ANY" in pos_map:
                return pos_map["ANY"]
            return list(pos_map.values())[0] if pos_map else []

        # 2. Fix #14: Try WordNet for real synonyms (optional)
        if self._use_wordnet:
            wordnet_syns = self._wordnet_alternatives(lemma, pos)
            if wordnet_syns:
                return wordnet_syns

        # 3. Return empty list — no suggestion is better than <synonym>
        return []

    def _wordnet_alternatives(self, lemma: str, pos: str) -> List[str]:
        """Fix #14: Use WordNet to find real synonyms (if nltk available)."""
        try:
            from nltk.corpus import wordnet as wn
            # Map spaCy POS to WordNet POS
            pos_map = {"NOUN": wn.NOUN, "VERB": wn.VERB, "ADJ": wn.ADJ, "ADV": wn.ADV}
            wn_pos = pos_map.get(pos)
            synsets = wn.synsets(lemma, pos=wn_pos) if wn_pos else wn.synsets(lemma)
            synonyms = []
            for syn in synsets[:3]:
                for lemma_obj in syn.lemmas():
                    word = lemma_obj.name().replace("_", " ")
                    if word.lower() != lemma.lower() and word not in synonyms:
                        synonyms.append(word)
                        if len(synonyms) >= 5:
                            break
                if len(synonyms) >= 5:
                    break
            return synonyms[:5]
        except Exception:
            return []

    def _check_collocations(self, sentences: List[str]) -> List[VocabularyIssue]:
        issues = []
        for sent_idx, sentence in enumerate(sentences):
            lower = sentence.lower()
            for wrong, correct in COLLOCATIONAL_FIXES.items():
                if wrong in lower:
                    issues.append(VocabularyIssue(
                        word=wrong,
                        frequency=1,
                        alternatives=[correct],
                        sentence_indices=[sent_idx],
                        issue_type="weak_vocabulary",
                        pos_context="COLLOCATION",
                    ))
        return issues
