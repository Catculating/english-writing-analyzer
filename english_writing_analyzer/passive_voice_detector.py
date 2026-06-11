"""
Passive Voice Detector (Feature 3)
====================================
Detects passive-voice constructions in sentences and, where possible,
suggests an equivalent active-voice rewrite.

Passive voice pattern (spaCy dependency labels)
------------------------------------------------
  auxpass  ← auxiliary "be" verb in passive
  nsubjpass ← the grammatical subject (the logical *object*)
  agent    ← optional "by + NP" phrase (the logical *subject*)

Examples
--------
  Passive  : "The task was completed by me."
  Active   : "I completed the task."

  Passive  : "The report has been reviewed."
  Active   : "Someone reviewed the report."  (no agent → unknown actor)

  Passive  : "Mistakes were made."
  Active   : "[actor] made mistakes."

Active-voice rewrite strategy
------------------------------
  If an agent (by-phrase) is present  → agent + verb + subject
  If no agent                          → flag only, no rewrite offered
  Always provides the original passive sentence + the suggested active form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Verbs of perception / cognition where passive is almost always acceptable
_PASSIVES_ALLOW_LIST = {
    "know", "understand", "see", "hear", "feel", "believe",
    "consider", "regard", "expect", "require", "allow",
    "born",  # "was born" is idiomatic
}


@dataclass
class PassiveVoiceIssue:
    sentence: str
    sentence_index: int
    passive_phrase: str          # e.g. "was completed"
    logical_subject: str         # e.g. "the task" (grammatical subject of passive)
    agent: Optional[str]         # e.g. "me" (from "by …") or None
    active_suggestion: str       # rewritten active sentence (or empty)
    explanation: str
    rule_id: str = "PASSIVE_VOICE"

    def to_dict(self) -> dict:
        return {
            "error_type": "Passive Voice",
            "sentence": self.sentence,
            "sentence_index": self.sentence_index,
            "passive_phrase": self.passive_phrase,
            "grammatical_subject": self.logical_subject,
            "agent": self.agent or "(unknown)",
            "active_suggestion": self.active_suggestion,
            "explanation": self.explanation,
            "rule_id": self.rule_id,
        }


class PassiveVoiceDetector:
    """
    Detects passive-voice constructions using spaCy dependency labels
    and generates active-voice suggestions where possible.
    """

    def detect(
        self,
        sentences: List[str],
        doc_tokens: List[List[Dict]],
    ) -> List[PassiveVoiceIssue]:
        """
        Args:
            sentences:   Plain-text sentences.
            doc_tokens:  Token dicts from TextPreprocessor.get_sentence_tokens().

        Returns:
            List of PassiveVoiceIssue objects.
        """
        issues: List[PassiveVoiceIssue] = []
        for idx, (sent, tokens) in enumerate(zip(sentences, doc_tokens)):
            issue = self._check_sentence(idx, sent, tokens)
            if issue:
                issues.append(issue)
        return issues

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _check_sentence(
        self, sent_idx: int, sentence: str, tokens: List[Dict]
    ) -> Optional[PassiveVoiceIssue]:
        """
        Detect a passive construction in a single sentence.
        Returns the first passive found (most sentences have at most one).
        """
        # Look for tokens with dep == "auxpass" (passive auxiliary)
        auxpass_tokens = [t for t in tokens if t["dep"] == "auxpass"]
        nsubjpass_tokens = [t for t in tokens if t["dep"] == "nsubjpass"]
        if not auxpass_tokens and not nsubjpass_tokens:
            return None

        # Find the main verb of the passive construction
        passive_verbs = [
            t for t in tokens
            if t["dep"] in ("ROOT", "conj") and t["pos"] == "VERB"
            and (
                any(
                    t2["dep"] == "auxpass" and t2.get("head_i") == t.get("i")
                    for t2 in tokens
                )
                or (t["tag"] in ("VBN",) and auxpass_tokens)
            )
        ]

        if not passive_verbs and nsubjpass_tokens:
            passive_verbs = [t for t in tokens if t["dep"] == "ROOT" and t["pos"] == "VERB"]

        if not passive_verbs:
            return None

        main_verb = passive_verbs[0]

        # Skip adjectival participles ("is broken" as adjective)
        if main_verb.get("dep") in ("acomp", "amod") or main_verb.get("pos") == "ADJ":
            return None

        # Skip allow-listed verbs
        if main_verb["lemma"].lower() in _PASSIVES_ALLOW_LIST:
            return None

        # ── Gather components ─────────────────────────────────────────────────
        # Grammatical subject of the passive (= logical object)
        nsubjpass_toks = nsubjpass_tokens
        logical_subj_text = (
            self._build_phrase(nsubjpass_toks[0], tokens)
            if nsubjpass_toks
            else "it"
        )

        # Passive verb phrase
        auxpass_toks = auxpass_tokens
        aux_text = " ".join(t["text"] for t in sorted(auxpass_toks, key=lambda x: x.get("i", 0)))
        passive_phrase = f"{aux_text} {main_verb['text']}".strip()

        # Agent (by-phrase)
        agent_text, agent_short = self._extract_agent(tokens)

        # ── Build active suggestion ────────────────────────────────────────────
        # Be conservative: if no agent and sentence is short, skip flagging
        if not agent_text and len(sentence.split()) < 8:
            return None

        active_suggestion = self._build_active(
            logical_subj_text, main_verb, agent_text, agent_short, sentence
        )

        explanation = (
            f'This sentence uses passive voice ("{passive_phrase}"). '
        )
        if agent_text:
            explanation += (
                f'The actor ("{agent_short}") appears in a "by" phrase. '
                f"Consider making the actor the subject: {active_suggestion}"
            )
        else:
            explanation += (
                "The actor is not mentioned. Active voice is generally clearer; "
                "consider specifying who performed the action."
            )

        return PassiveVoiceIssue(
            sentence=sentence,
            sentence_index=sent_idx,
            passive_phrase=passive_phrase,
            logical_subject=logical_subj_text,
            agent=agent_short,
            active_suggestion=active_suggestion,
            explanation=explanation,
        )

    # ── Phrase builders ───────────────────────────────────────────────────────

    def _build_phrase(self, head_tok: Dict, tokens: List[Dict]) -> str:
        """Collect a simple NP: determiners/adjectives/noun."""
        phrase_parts: List[Dict] = [head_tok]
        for t in tokens:
            if t["head"] == head_tok["text"] and t["dep"] in (
                "det", "amod", "compound", "poss", "nummod"
            ):
                phrase_parts.append(t)
        phrase_parts.sort(key=lambda x: tokens.index(x) if x in tokens else 0)
        return " ".join(p["text"] for p in phrase_parts)

    def _extract_agent(
        self, tokens: List[Dict]
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Extract the "by NP" agent phrase.
        Returns (full_phrase, head_noun_only).
        """
        # Look for a preposition "by" with dep == "agent"
        agent_preps = [t for t in tokens if t["dep"] == "agent" and t["text"].lower() == "by"]
        if not agent_preps:
            # fallback: "by" with pobj
            agent_preps = [t for t in tokens if t["text"].lower() == "by"
                           and t["pos"] == "ADP"]
        if not agent_preps:
            return None, None

        by_tok = agent_preps[0]
        # Collect pobj of "by"
        pobj_toks = [t for t in tokens if t["head"] == by_tok["text"] and t["dep"] == "pobj"]
        if not pobj_toks:
            pobj_toks = [t for t in tokens if t["dep"] == "pobj"]

        if not pobj_toks:
            return None, None

        head_noun = pobj_toks[0]
        full_phrase = self._build_phrase(head_noun, tokens)
        return full_phrase, head_noun["text"]

    def _build_active(
        self,
        logical_subj: str,
        main_verb: Dict,
        agent_full: Optional[str],
        agent_short: Optional[str],
        original: str,
    ) -> str:
        """
        Construct an active-voice version of the sentence.
        """
        verb_base = main_verb["lemma"]

        if agent_full:
            # Capitalise the agent as new subject
            new_subject = agent_full.capitalize()
            # Use simple past (keep tense from original)
            verb_form = _past_tense(verb_base)
            return f"{new_subject} {verb_form} {logical_subj}."
        else:
            verb_form = _past_tense(verb_base)
            return f"[Actor] {verb_form} {logical_subj}."


# ── Minimal morphology helper ─────────────────────────────────────────────────

_IRREGULAR_PAST: Dict[str, str] = {
    "be": "was", "have": "had", "do": "did", "go": "went",
    "make": "made", "take": "took", "come": "came", "see": "saw",
    "give": "gave", "know": "knew", "get": "got", "find": "found",
    "think": "thought", "tell": "told", "say": "said", "leave": "left",
    "write": "wrote", "bring": "brought", "buy": "bought", "build": "built",
    "complete": "completed", "review": "reviewed", "send": "sent",
    "read": "read", "lead": "led", "run": "ran", "begin": "began",
    "hold": "held", "keep": "kept", "let": "let", "mean": "meant",
    "meet": "met", "pay": "paid", "put": "put", "set": "set",
    "show": "showed", "sit": "sat", "speak": "spoke", "teach": "taught",
    "wear": "wore", "win": "won",
}


def _past_tense(verb: str) -> str:
    if verb in _IRREGULAR_PAST:
        return _IRREGULAR_PAST[verb]
    if verb.endswith("e"):
        return verb + "d"
    if verb.endswith("y") and verb[-2] not in "aeiou":
        return verb[:-1] + "ied"
    if (len(verb) >= 3
            and verb[-1] not in "aeiouwy"
            and verb[-2] in "aeiou"
            and verb[-3] not in "aeiou"):
        return verb + verb[-1] + "ed"   # consonant doubling
    return verb + "ed"
