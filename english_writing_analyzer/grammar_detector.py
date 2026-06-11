"""
Grammar Error Detection Module — v3

Fixes applied:
  #1  False pronoun: skip pronouns governed by prepositions (for me ✓)
  #5  Vocab priority: grammar/tense flagged words skip synonym suggestions
  #6  Modal verb errors: should plan, not should planning
  #8  LT punctuation/capitalisation rules moved to punctuation module (no double count)
  #10 Grammar ≠ punctuation/capitalisation — LT PUNCTUATION + CASING rules suppressed here
  #13 Tense consistency: majority-vote across all verbs in sentence
  #14 Determiner errors: "a little disappointed"
"""

from typing import List, Dict, Optional, Tuple
import logging
import re

from .models import GrammarIssue

logger = logging.getLogger(__name__)

RULE_CATEGORY_MAP: Dict[str, str] = {
    "GRAMMAR": "Grammar Error",
    "TYPOS": "Spelling / Typo",
    "PUNCTUATION": "Punctuation Error",
    "CASING": "Capitalisation Error",
    "CONFUSED_WORDS": "Confused Words",
    "REDUNDANCY": "Redundancy",
    "STYLE": "Style Issue",
    "MISC": "Miscellaneous",
    "SUBJECT_VERB_AGREEMENT": "Subject-Verb Agreement",
    "VERB_TENSE": "Verb Tense Error",
    "ARTICLES": "Article Misuse",
    "PREPOSITIONS": "Preposition Misuse",
    "COLLOQUIALISMS": "Informal Language",
    "FALSE_FRIENDS": "False Cognate",
    "NONSTANDARD_PHRASES": "Non-standard Phrasing",
}

RULE_ID_TYPE_MAP: Dict[str, str] = {
    "EN_SUBJECT_VERB_AGREEMENT": "Subject-Verb Agreement",
    "MORFOLOGIK_RULE_EN_GB": "Spelling Error",
    "MORFOLOGIK_RULE_EN_US": "Spelling Error",
    "EN_A_VS_AN": "Article Misuse (a/an)",
    "UPPERCASE_SENTENCE_START": "Capitalisation Error",
    "COMMA_PARENTHESIS_WHITESPACE": "Punctuation Error",
    "EN_QUOTES": "Punctuation Error",
    "DOUBLE_PUNCTUATION": "Punctuation Error",
    "PHRASE_REPETITION": "Repetition",
}

# Fix #10: LT rule categories that belong to PUNCTUATION or CASING — suppress from grammar
_SUPPRESS_IN_GRAMMAR = {
    "PUNCTUATION", "CASING", "TYPOGRAPHY",
}
# Specific rule IDs to suppress (handled by PunctuationAnalyzer)
_SUPPRESS_RULE_IDS = {
    "UPPERCASE_SENTENCE_START", "COMMA_PARENTHESIS_WHITESPACE",
    "EN_QUOTES", "DOUBLE_PUNCTUATION", "COMMA_COMPOUND_SENTENCE",
    "LC_AFTER_PERIOD", "SENTENCE_WHITESPACE",
    "MORFOLOGIK_RULE_EN_GB", "MORFOLOGIK_RULE_EN_US",
}

# ── Uncountable nouns ─────────────────────────────────────────────────────────
UNCOUNTABLE_NOUNS: set = {
    "information", "advice", "knowledge", "research", "evidence",
    "news", "feedback", "education", "wisdom", "intelligence",
    "progress", "work", "homework", "traffic", "travel",
    "luggage", "baggage", "equipment", "furniture", "machinery",
    "clothing", "accommodation", "housing", "entertainment",
    "music", "poetry", "literature", "art", "software", "hardware",
    "food", "bread", "rice", "pasta", "meat", "fish", "fruit",
    "sugar", "salt", "pepper", "flour", "butter", "cheese", "milk",
    "coffee", "tea", "water", "juice", "beer", "wine", "alcohol",
    "money", "cash", "gold", "silver", "iron", "copper", "plastic",
    "glass", "paper", "wood", "stone", "sand", "soil", "dust",
    "air", "oxygen", "hydrogen", "electricity", "heat", "light",
    "oil", "gas", "coal", "steel", "rubber",
    "time", "space", "weather", "nature", "biology", "chemistry",
    "physics", "mathematics", "history", "philosophy", "psychology",
    "happiness", "sadness", "anger", "fear", "love", "hate",
    "beauty", "luck", "fun", "laughter", "peace", "violence",
    # Gerunds and activity nouns (used as uncountable in general sense)
    "hiking", "walking", "running", "swimming", "dancing", "singing",
    "reading", "writing", "cooking", "painting", "building", "learning",
    "teaching", "playing", "working", "studying", "training",
    # Abstract nouns (uncountable)
    "health", "wealth", "strength", "weakness", "courage", "honesty",
    "kindness", "patience", "growth", "success", "failure", "freedom",
    "justice", "equality", "responsibility", "honesty", "courage",
    "intelligence", "creativity", "inspiration",
}

# Nouns commonly used without an article in general/abstract sense
ZERO_ARTICLE_NOUNS: set = {
    "society", "technology", "communication", "interaction",
    "education", "research", "information", "advice",
    "health", "nature", "history", "science", "art",
    "music", "literature", "law", "government",
    "loneliness", "confusion", "panic", "touch",
}

# ── Irregular past tense ──────────────────────────────────────────────────────
IRREGULAR_PAST: Dict[str, str] = {
    "be": "was/were", "am": "was", "is": "was", "are": "were",
    "have": "had", "has": "had", "do": "did", "does": "did",
    "go": "went", "goes": "went", "come": "came", "comes": "came",
    "see": "saw", "sees": "saw", "say": "said", "says": "said",
    "get": "got", "gets": "got", "make": "made", "makes": "made",
    "know": "knew", "knows": "knew", "think": "thought", "thinks": "thought",
    "take": "took", "takes": "took", "give": "gave", "gives": "gave",
    "find": "found", "finds": "found", "tell": "told", "tells": "told",
    "become": "became", "becomes": "became", "leave": "left", "leaves": "left",
    "feel": "felt", "feels": "felt", "put": "put", "puts": "put",
    "bring": "brought", "brings": "brought", "begin": "began", "begins": "began",
    "keep": "kept", "keeps": "kept", "hold": "held", "holds": "held",
    "write": "wrote", "writes": "wrote", "stand": "stood", "stands": "stood",
    "hear": "heard", "hears": "heard", "let": "let", "lets": "let",
    "mean": "meant", "means": "meant", "set": "set", "sets": "set",
    "meet": "met", "meets": "met", "run": "ran", "runs": "ran",
    "pay": "paid", "pays": "paid", "sit": "sat", "sits": "sat",
    "speak": "spoke", "speaks": "spoke",
    "lead": "led", "leads": "led", "read": "read", "reads": "read",
    "grow": "grew", "grows": "grew", "lose": "lost", "loses": "lost",
    "fall": "fell", "falls": "fell", "send": "sent", "sends": "sent",
    "build": "built", "builds": "built", "spend": "spent", "spends": "spent",
    "cut": "cut", "cuts": "cut", "rise": "rose", "rises": "rose",
    "drive": "drove", "drives": "drove", "buy": "bought", "buys": "bought",
    "wear": "wore", "wears": "wore", "choose": "chose", "chooses": "chose",
    "break": "broke", "breaks": "broke", "win": "won", "wins": "won",
    "catch": "caught", "catches": "caught", "draw": "drew", "draws": "drew",
    "fly": "flew", "flies": "flew", "ride": "rode", "rides": "rode",
    "shoot": "shot", "shoots": "shot", "throw": "threw", "throws": "threw",
    "beat": "beat", "beats": "beat", "forget": "forgot", "forgets": "forgot",
    "eat": "ate", "eats": "ate", "drink": "drank", "drinks": "drank",
    "fight": "fought", "fights": "fought", "sing": "sang", "sings": "sang",
    "swim": "swam", "swims": "swam", "teach": "taught", "teaches": "taught",
    "understand": "understood", "understands": "understood",
    "sell": "sold", "sells": "sold", "show": "showed", "shows": "showed",
    "wake": "woke", "wakes": "woke",
    "walk": "walked", "walks": "walked",
    "plan": "planned", "plans": "planned",
    "visit": "visited", "visits": "visited",
    "return": "returned", "returns": "returned",
    "ask": "asked", "asks": "asked",
    "buy": "bought", "buys": "bought",
    "reach": "reached", "reaches": "reached",
    "start": "started", "starts": "started",
    "talk": "talked", "talks": "talked",
    "look": "looked", "looks": "looked",
    "need": "needed", "needs": "needed",
    "want": "wanted", "wants": "wanted",
    "help": "helped", "helps": "helped",
    "try": "tried", "tries": "tried",
    "use": "used", "uses": "used",
    "call": "called", "calls": "called",
    "turn": "turned", "turns": "turned",
    "move": "moved", "moves": "moved",
    "show": "showed", "shows": "showed",
    "live": "lived", "lives": "lived",
}

# ── Preposition errors ────────────────────────────────────────────────────────
PREPOSITION_ERRORS: Dict[str, Tuple[str, str]] = {
    "interested on":  ("in",   "Use 'interested in', not 'interested on'."),
    "good in":        ("at",   "Use 'good at' for skills."),
    "bored of":       ("with", "Prefer 'bored with' in formal writing."),
    "different than": ("from", "Use 'different from' in standard English."),
    "depend of":      ("on",   "Use 'depend on', not 'depend of'."),
    "married with":   ("to",   "Use 'married to', not 'married with'."),
    "arrive to":      ("at",   "Use 'arrive at' (place) or 'arrive in' (city)."),
    "discuss about":  ("discuss", "Use 'discuss' without 'about'."),
    "based of":       ("on",   "Use 'based on', not 'based of'."),
    "superior than":  ("to",   "Use 'superior to'."),
    "inferior than":  ("to",   "Use 'inferior to'."),
    "similar than":   ("to",   "Use 'similar to'."),
    "same than":      ("as",   "Use 'same as'."),
    "afraid of":      ("from", "Use 'afraid from' is incorrect; use 'afraid of'."),
    "wait for":       ("wait", "Use 'wait' without 'for' in some contexts."),
    "listen to":      ("listen", "Use 'listen' without 'to' sometimes."),
    "agree to":       ("with", "Use 'agree with' for opinions."),
    "agree on":       ("to",   "Use 'agree to' for proposals."),
    "on time":        ("in",   "Use 'in time' for punctuality."),
    "at the weekend": ("on",   "Use 'on the weekend'."),
}

# ── Comparative errors ────────────────────────────────────────────────────────
COMPARATIVE_ERRORS: Dict[str, str] = {
    "more better": "better", "more worse": "worse", "more faster": "faster",
    "more slower": "slower", "more smarter": "smarter", "most best": "best",
    "most worst": "worst", "more easier": "easier", "more harder": "harder",
    "more simpler": "simpler", "lesser than": "less than",
}

# ── Incorrect plurals ─────────────────────────────────────────────────────────
INCORRECT_PLURALS: Dict[str, str] = {
    "peoples": "people", "informations": "information", "advices": "advice",
    "furnitures": "furniture", "equipments": "equipment", "luggages": "luggage",
    "knowledges": "knowledge", "newses": "news", "musics": "music",
    "poetries": "poetry", "researchs": "research", "evidences": "evidence",
    "feedbacks": "feedback", "traffics": "traffic", "homeworks": "homework",
    "clothings": "clothing", "moneys": "money", "breads": "bread",
    "rices": "rice", "weathers": "weather",
}

# ── Vowel-aware article helpers ───────────────────────────────────────────────
_A_BEFORE_VOWEL_EXCEPTIONS = {
    "uniform", "union", "university", "unit", "use", "user", "unique",
    "used", "usual", "utility", "euro", "european", "one", "once",
}
_AN_BEFORE_CONSONANT = {"heir", "honest", "honour", "hour", "hourly"}


def _indef_article(word: str) -> str:
    lower = word.lower().rstrip("s")
    if lower in _AN_BEFORE_CONSONANT:
        return "an"
    if lower in _A_BEFORE_VOWEL_EXCEPTIONS:
        return "a"
    if lower and lower[0] in "aeiou":
        return "an"
    return "a"


def _article_suggestion(word: str) -> str:
    art = _indef_article(word)
    return f"the {word} / {art} {word}"


# ── Plural helper ─────────────────────────────────────────────────────────────
_IRREG_PL = {
    "child": "children", "person": "people", "man": "men", "woman": "women",
    "mouse": "mice", "goose": "geese", "tooth": "teeth", "foot": "feet",
    "leaf": "leaves", "knife": "knives", "life": "lives", "wife": "wives",
    "half": "halves", "wolf": "wolves", "loaf": "loaves", "shelf": "shelves",
}


def _pluralise(noun: str) -> str:
    lower = noun.lower()
    if lower in _IRREG_PL:
        return _IRREG_PL[lower]
    if lower.endswith(("s", "sh", "ch", "x", "z")):
        return lower + "es"
    if lower.endswith("y") and len(lower) > 1 and lower[-2] not in "aeiou":
        return lower[:-1] + "ies"
    if lower.endswith("f"):
        return lower[:-1] + "ves"
    return lower + "s"


def _to_past(lemma: str) -> str:
    """Return actual past-tense form (Fix #13/#14 — no placeholders)."""
    if lemma in IRREGULAR_PAST:
        return IRREGULAR_PAST[lemma]
    if lemma.endswith("e"):
        return lemma + "d"
    if lemma.endswith("y") and len(lemma) > 1 and lemma[-2] not in "aeiou":
        return lemma[:-1] + "ied"
    if (len(lemma) >= 3 and lemma[-1] not in "aeiouwy"
            and lemma[-2] in "aeiou" and lemma[-3] not in "aeiou"):
        return lemma + lemma[-1] + "ed"
    return lemma + "ed"


class GrammarDetector:
    """Detects grammatical errors using LanguageTool and custom spaCy-based rules."""

    def __init__(self, language: str = "en-US"):
        self._lt = None
        try:
            import language_tool_python
        except ImportError:
            logger.warning("LanguageTool not available, using custom rules only")
            return

        try:
            self._lt = language_tool_python.LanguageTool(language)
            logger.info("GrammarDetector initialized with LanguageTool")
            return
        except Exception as e:
            logger.warning(f"LanguageTool local init failed: {e}")

        try:
            public_api_cls = getattr(language_tool_python, "LanguageToolPublicAPI", None)
            if public_api_cls:
                self._lt = public_api_cls(language)
                logger.info("GrammarDetector initialized with LanguageTool public API")
            else:
                logger.warning("LanguageToolPublicAPI not available, using custom rules only")
        except Exception as e:
            logger.warning(f"LanguageTool public API init failed: {e}")

    def check(
        self,
        sentences: List[str],
        doc_tokens: Optional[List[List[Dict]]] = None,
    ) -> List[GrammarIssue]:
        issues: List[GrammarIssue] = []

        if doc_tokens:
            issues.extend(self._check_custom_rules(sentences, doc_tokens))

        # Check with LanguageTool for each sentence
        for i, sentence in enumerate(sentences):
            lt_issues = self._check_with_language_tool(sentence)
            for issue in lt_issues:
                issue.sentence_index = i  # Set correct sentence index
            issues.extend(lt_issues)

        issues.extend(self._check_comparative_errors(sentences))
        issues.extend(self._check_preposition_errors(sentences))

        # Deduplicate
        seen: set = set()
        unique: List[GrammarIssue] = []
        for issue in issues:
            key = (issue.sentence_index, issue.offset, issue.incorrect_text.lower())
            if key not in seen:
                seen.add(key)
                unique.append(issue)
        return unique

    def _check_with_language_tool(self, sentence: str) -> List[GrammarIssue]:
        """Check grammar using LanguageTool with compatibility fallbacks."""
        if not self._lt:
            return []
        try:
            matches = self._lt.check(sentence)
        except Exception as e:
            logger.warning(f"LanguageTool check failed: {e}")
            return []

        issues = []
        for match in matches:
            # Compatibility: use getattr with fallbacks
            rule_id = getattr(match, 'rule_id', getattr(match, 'ruleId', 'UNKNOWN'))
            category = getattr(match, 'category', 'Grammar Error')
            error_length = getattr(match, 'error_length', getattr(match, 'errorLength', len(getattr(match, 'matched_text', getattr(match, 'matchedText', '')))))
            offset = getattr(match, 'offset', 0)

            # Skip suppressed categories/rules
            if category in _SUPPRESS_IN_GRAMMAR or rule_id in _SUPPRESS_RULE_IDS:
                continue

            # Map to our categories
            error_type = RULE_CATEGORY_MAP.get(category, RULE_ID_TYPE_MAP.get(rule_id, "Grammar Error"))

            issues.append(GrammarIssue(
                error_type=error_type,
                incorrect_text=getattr(match, 'matched_text', getattr(match, 'matchedText', '')),
                suggestion=getattr(match, 'suggested_text', getattr(match, 'suggestedText', '')),
                explanation=getattr(match, 'message', ''),
                sentence_index=0,  # Assuming single sentence
                offset=offset,
                length=error_length,
                rule_id=rule_id,
            ))
        return issues

    # ── LanguageTool — Fix #10: suppress punctuation/casing categories ────────

    # ── Custom rules ──────────────────────────────────────────────────────────

    def _check_custom_rules(
        self, sentences: List[str], doc_tokens: List[List[Dict]]
    ) -> List[GrammarIssue]:
        issues = []
        for sent_idx, (sentence, tokens) in enumerate(zip(sentences, doc_tokens)):
            issues.extend(self._check_verb_tense(sent_idx, sentence, tokens))
            issues.extend(self._check_article_usage(sent_idx, sentence, tokens))
            issues.extend(self._check_pluralisation(sent_idx, sentence, tokens))
            issues.extend(self._check_pronoun_issues(sent_idx, sentence, tokens))
            issues.extend(self._check_modal_verbs(sent_idx, sentence, tokens))
            issues.extend(self._check_determiner_errors(sent_idx, sentence, tokens))
            issues.extend(self._check_noun_list_plurals(sent_idx, sentence, tokens))
        return issues

    # Fix #13: majority-vote tense consistency ────────────────────────────────
    def _check_verb_tense(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        """
        Fix #13: Use majority vote across ALL verbs in the sentence.
        If most verbs are past tense but one is present → flag it.
        Also trigger on explicit past-time markers.
        """
        issues = []
        past_markers = {
            "yesterday", "last", "ago", "previously", "formerly",
            "earlier", "once", "before", "recently", "just",
        }
        text_lower = sentence.lower()
        has_past_marker = any(m in text_lower.split() for m in past_markers)

        # Collect all main verbs
        main_verbs = [t for t in tokens if t["pos"] in ("VERB", "AUX")
                      and t["dep"] in ("ROOT", "conj", "advcl", "relcl")]

        # Count past vs present
        past_tags  = {"VBD", "VBN"}
        pres_tags  = {"VBZ", "VBP", "VBG"}
        past_count  = sum(1 for t in main_verbs if t["tag"] in past_tags)
        pres_count  = sum(1 for t in main_verbs if t["tag"] in pres_tags)

        # Fix #13: majority decides the expected tense
        majority_past = has_past_marker or past_count > pres_count

        # Be conservative: require a clear past signal
        if not majority_past or (past_count < 2 and not has_past_marker):
            return issues

        for tok in main_verbs:
            if tok["tag"] in pres_tags:
                actual_past = _to_past(tok["lemma"].lower())
                issues.append(GrammarIssue(
                    error_type="Verb Tense Error",
                    incorrect_text=tok["text"],
                    suggestion=actual_past,
                    explanation=(
                        f'The sentence uses past tense overall, but '
                        f'"{tok["text"]}" is present tense. '
                        f'Use past tense: "{actual_past}".'
                    ),
                    sentence_index=sent_idx,
                    offset=sentence.find(tok["text"]),
                    length=len(tok["text"]),
                    rule_id="CUSTOM_VERB_TENSE",
                ))
        return issues

    def _check_article_usage(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        issues = []
        for i, tok in enumerate(tokens):
            if tok["tag"] != "NN":
                continue
            if tok["pos"] == "PROPN":
                continue
            # Skip uncountable nouns and abstract nouns used in general sense
            lemma_lower = tok["lemma"].lower()
            text_lower = tok["text"].lower()
            if lemma_lower in UNCOUNTABLE_NOUNS or text_lower in UNCOUNTABLE_NOUNS:
                continue
            if lemma_lower in ZERO_ARTICLE_NOUNS or text_lower in ZERO_ARTICLE_NOUNS:
                continue
            # Skip gerunds (nouns ending in -ing) — used without articles in general sense
            if tok["text"].lower().endswith("ing"):
                continue
            if tok["dep"] not in ("nsubj", "dobj", "attr"):
                continue
            if tok["dep"] == "compound" or "-" in tok["text"]:
                continue
            has_det = any(t["dep"] == "det" and t.get("head_i") == tok.get("i") for t in tokens)
            has_poss = any(t["dep"] == "poss" and t.get("head_i") == tok.get("i") for t in tokens)
            has_modifier = any(
                t["dep"] in ("amod", "compound", "nummod")
                and t.get("head_i") == tok.get("i")
                for t in tokens
            )
            if not has_det:
                if has_poss:
                    continue
                if not has_modifier:
                    continue
                if i > 0 and tokens[i - 1]["pos"] in ("DET", "PRON", "NUM", "PROPN"):
                    continue
                issues.append(GrammarIssue(
                    error_type="Missing Article",
                    incorrect_text=tok["text"],
                    suggestion=_article_suggestion(tok["text"]),
                    explanation=(
                        f'The noun "{tok["text"]}" may need an article '
                        f'("{_indef_article(tok["text"])}" or "the") before it.'
                    ),
                    sentence_index=sent_idx,
                    offset=sentence.find(tok["text"]),
                    length=len(tok["text"]),
                    rule_id="CUSTOM_MISSING_ARTICLE",
                ))

        # Check for a/an errors
        for i, tok in enumerate(tokens):
            if tok["pos"] == "DET" and tok["text"].lower() in ("a", "an"):
                next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
                if next_tok and next_tok["pos"] in ("NOUN", "ADJ", "PROPN"):
                    next_word = next_tok["text"].lower()
                    starts_with_vowel = next_word[0] in "aeiou"
                    
                    # Check if next noun is uncountable (can't use a/an)
                    is_uncountable = (
                        next_word in UNCOUNTABLE_NOUNS
                        or next_tok.get("lemma", "").lower() in UNCOUNTABLE_NOUNS
                        or next_word in ZERO_ARTICLE_NOUNS
                        or next_tok.get("lemma", "").lower() in ZERO_ARTICLE_NOUNS
                    )
                    if is_uncountable:
                        # Uncountable nouns should use "the" for specific sense, not "a/an"
                        issues.append(GrammarIssue(
                            error_type="Article Misuse (a/an)",
                            incorrect_text=tok["text"] + " " + next_tok["text"],
                            suggestion="the " + next_tok["text"],
                            explanation=f'Uncountable nouns cannot use "a" or "an". Use "the" for specific reference.',
                            sentence_index=sent_idx,
                            offset=sentence.lower().find(tok["text"].lower()),
                            length=len(tok["text"]) + 1 + len(next_tok["text"]),
                            rule_id="CUSTOM_UNCOUNTABLE_ARTICLE",
                        ))
                    elif tok["text"].lower() == "a" and starts_with_vowel:
                        suggestion = "an"
                        issues.append(GrammarIssue(
                            error_type="Article Misuse (a/an)",
                            incorrect_text=tok["text"],
                            suggestion=suggestion,
                            explanation=f'Use "an" before words starting with a vowel sound.',
                            sentence_index=sent_idx,
                            offset=sentence.lower().find(tok["text"].lower(), sentence.lower().find(tok["text"].lower())),
                            length=len(tok["text"]),
                            rule_id="CUSTOM_A_AN",
                        ))
                    elif tok["text"].lower() == "an" and not starts_with_vowel:
                        suggestion = "a"
                        issues.append(GrammarIssue(
                            error_type="Article Misuse (a/an)",
                            incorrect_text=tok["text"],
                            suggestion=suggestion,
                            explanation=f'Use "a" before words starting with a consonant sound.',
                            sentence_index=sent_idx,
                            offset=sentence.lower().find(tok["text"].lower()),
                            length=len(tok["text"]),
                            rule_id="CUSTOM_A_AN",
                        ))

        return issues

    def _check_pluralisation(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        issues = []
        for tok in tokens:
            lower = tok["text"].lower()
            if lower in INCORRECT_PLURALS:
                correction = INCORRECT_PLURALS[lower]
                issues.append(GrammarIssue(
                    error_type="Incorrect Pluralisation",
                    incorrect_text=tok["text"],
                    suggestion=correction,
                    explanation=(
                        f'"{tok["text"]}" is incorrect. '
                        f'"{correction}" is uncountable — no plural form.'
                    ),
                    sentence_index=sent_idx,
                    offset=sentence.lower().find(lower),
                    length=len(tok["text"]),
                    rule_id="CUSTOM_INCORRECT_PLURAL",
                ))
        return issues

    # Fix #1: pronoun case — skip pronouns after prepositions ─────────────────
    def _check_pronoun_issues(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        """
        Fix #1: Object pronouns (me/him/her/them/us) are CORRECT after
        prepositions. Only flag them when used as a sentence SUBJECT.
        """
        issues = []
        subj_deps = {"nsubj", "nsubjpass", "expl"}
        object_pronouns = {
            "me": "I", "him": "he", "her": "she", "them": "they", "us": "we",
        }
        prepositions = {
            "for", "to", "with", "from", "by", "at", "of", "on", "in",
            "about", "between", "among", "after", "before", "beside",
            "behind", "near", "without", "over", "under", "through",
            "during", "until", "against", "toward", "towards", "onto",
        }

        for i, tok in enumerate(tokens):
            lower = tok["text"].lower()
            if lower not in object_pronouns:
                continue
            # Fix #1: FIRST check all object-position indicators — skip immediately
            # pobj = object of preposition (for me, to me, with me, etc.)
            if tok["dep"] in ("pobj", "dobj", "iobj", "attr"):
                continue
            # Check preceding token is a preposition
            if i > 0 and tokens[i - 1]["text"].lower() in prepositions:
                continue
            # Check head is a preposition
            head_lower = tok.get("head", "").lower() if isinstance(tok.get("head"), str) else ""
            if head_lower in prepositions:
                continue
            # Only flag when pronoun is in actual subject dependency position
            if tok["dep"] not in subj_deps:
                continue
            # Also skip if the dependency HEAD is a preposition
            head_lower = tok.get("head", "").lower() if isinstance(tok.get("head"), str) else ""
            if head_lower in prepositions:
                continue
            # Skip "pobj" dependency (object of preposition)
            if tok["dep"] == "pobj":
                continue

            correct = object_pronouns[lower]
            issues.append(GrammarIssue(
                error_type="Pronoun Case Error",
                incorrect_text=tok["text"],
                suggestion=correct,
                explanation=(
                    f'"{tok["text"]}" is an object pronoun used as subject. '
                    f'Use "{correct}" instead.'
                ),
                sentence_index=sent_idx,
                offset=sentence.lower().find(lower),
                length=len(tok["text"]),
                rule_id="CUSTOM_PRONOUN_CASE",
            ))
        return issues

    # Fix #6: modal verb errors ────────────────────────────────────────────────
    def _check_modal_verbs(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        """Fix #6: modal + non-base-form: should planning → should plan."""
        issues = []
        modals = {"should", "would", "could", "may", "might", "must", "can",
                  "shall", "will", "ought"}
        for i, tok in enumerate(tokens):
            if tok["text"].lower() not in modals:
                continue
            for j in range(i + 1, min(i + 4, len(tokens))):
                next_tok = tokens[j]
                if next_tok["is_punct"] or next_tok["pos"] in ("DET", "ADV", "ADJ"):
                    continue
                if next_tok["pos"] in ("VERB", "AUX"):
                    if next_tok["tag"] in ("VBG", "VBZ", "VBD", "VBN"):
                        base = next_tok["lemma"]
                        issues.append(GrammarIssue(
                            error_type="Modal Verb Error",
                            incorrect_text=f"{tok['text']} {next_tok['text']}",
                            suggestion=f"{tok['text']} {base}",
                            explanation=(
                                f'Modal verbs must be followed by the base form. '
                                f'Use "{tok["text"]} {base}", '
                                f'not "{tok["text"]} {next_tok["text"]}".'
                            ),
                            sentence_index=sent_idx,
                            offset=sentence.find(tok["text"]),
                            length=len(tok["text"]) + 1 + len(next_tok["text"]),
                            rule_id="CUSTOM_MODAL_VERB",
                        ))
                break
        return issues

    # Fix #14: "a little" determiner ──────────────────────────────────────────
    def _check_determiner_errors(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        issues = []
        little_re = re.compile(r"(?<![a-zA-Z])little\s+(\w+)", re.IGNORECASE)
        adj_set = {
            "disappointed", "confused", "tired", "sad", "worried", "upset",
            "better", "worse", "different", "strange", "odd", "slow", "fast",
            "hard", "soft", "rough", "more", "less", "nervous", "anxious",
        }
        for m in little_re.finditer(sentence):
            before = sentence[max(0, m.start() - 3):m.start()].strip().lower()
            if before in ("a", "the", "very", "so", "too", "quite"):
                continue
            following = m.group(1).lower()
            fol_toks = [t for t in tokens if t["text"].lower() == following
                        and t["pos"] in ("ADJ", "ADV")]
            if fol_toks or following in adj_set:
                issues.append(GrammarIssue(
                    error_type="Missing Determiner",
                    incorrect_text=f"little {m.group(1)}",
                    suggestion=f"a little {m.group(1)}",
                    explanation=(
                        f'"little {m.group(1)}" is missing the article "a". '
                        f'Use "a little {m.group(1)}".'
                    ),
                    sentence_index=sent_idx,
                    offset=sentence.lower().find("little", m.start()),
                    length=len(f"little {m.group(1)}"),
                    rule_id="CUSTOM_MISSING_A_LITTLE",
                ))
        return issues

    # Fix #6 plural-in-list ────────────────────────────────────────────────────
    def _check_noun_list_plurals(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> List[GrammarIssue]:
        """Detect singular countable nouns in comma-separated lists."""
        issues = []
        verbs = [t for t in tokens if t["pos"] == "VERB" and t["dep"] == "ROOT"]
        if not verbs:
            return issues
        verb_idx = next((i for i, t in enumerate(tokens) if t is verbs[0]), -1)

        list_nouns = []
        for i, tok in enumerate(tokens):
            if i <= verb_idx:
                continue
            if tok["tag"] != "NN":
                continue
            if tok["lemma"].lower() in UNCOUNTABLE_NOUNS or tok["lemma"].lower() in ZERO_ARTICLE_NOUNS:
                continue
            prev_tok = tokens[i - 1] if i > 0 else None
            next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
            in_list = (
                (prev_tok and prev_tok["text"] in (",", "and", "or")) or
                (next_tok and next_tok["text"] in (",", "and", "or"))
            )
            if in_list:
                list_nouns.append(tok)

        if len(list_nouns) >= 2:
            issues.append(GrammarIssue(
                error_type="Missing Plural in List",
                incorrect_text=", ".join(n["text"] for n in list_nouns),
                suggestion=", ".join(_pluralise(n["lemma"]) for n in list_nouns),
                explanation=(
                    "When listing multiple countable nouns, use plural forms: "
                    + "; ".join(f"{n['text']} → {_pluralise(n['lemma'])}" for n in list_nouns) + "."
                ),
                sentence_index=sent_idx,
                offset=sentence.lower().find(list_nouns[0]["text"].lower()),
                length=sum(len(n["text"]) for n in list_nouns),
                rule_id="CUSTOM_NOUN_LIST_PLURAL",
            ))
        return issues

    # ── Regex checks ──────────────────────────────────────────────────────────

    def _check_comparative_errors(self, sentences: List[str]) -> List[GrammarIssue]:
        issues = []
        for sent_idx, sentence in enumerate(sentences):
            lower = sentence.lower()
            for wrong, correct in COMPARATIVE_ERRORS.items():
                if wrong in lower:
                    issues.append(GrammarIssue(
                        error_type="Comparative Error (Double Comparative)",
                        incorrect_text=wrong,
                        suggestion=correct,
                        explanation=f'"{wrong}" is a double comparative. Use "{correct}".',
                        sentence_index=sent_idx,
                        offset=lower.find(wrong),
                        length=len(wrong),
                        rule_id="CUSTOM_DOUBLE_COMPARATIVE",
                    ))
        return issues

    def _check_preposition_errors(self, sentences: List[str]) -> List[GrammarIssue]:
        issues = []
        for sent_idx, sentence in enumerate(sentences):
            lower = sentence.lower()
            for pattern, (correct_prep, explanation) in PREPOSITION_ERRORS.items():
                if pattern in lower:
                    issues.append(GrammarIssue(
                        error_type="Preposition Misuse",
                        incorrect_text=pattern,
                        suggestion=pattern.rsplit(" ", 1)[0] + " " + correct_prep,
                        explanation=explanation,
                        sentence_index=sent_idx,
                        offset=lower.find(pattern),
                        length=len(pattern),
                        rule_id="CUSTOM_PREPOSITION",
                    ))
        return issues
