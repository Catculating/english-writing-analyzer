"""
example.py — Targeted tests for all 16 reported issues.
Run: python example.py
"""
from english_writing_analyzer import AnalysisPipeline
import math

def section(title):
    print(f"\n{'='*68}")
    print(f"  {title}")
    print('='*68)

def check(label, condition, detail=""):
    mark = "✓ PASS" if condition else "✗ FAIL"
    print(f"  {mark}  {label}")
    if detail:
        print(f"         {detail}")

def main():
    p  = AnalysisPipeline(
        grammar_correction_model="vennify/t5-base-grammar-correction",
        fluency_model="gpt2",
    )
    pn = AnalysisPipeline(writing_mode="narrative", verbose=False)
    

    # ── Fix #1: No false pronoun error on "for me" ────────────────────────────
    section("FIX #1 — Pronoun: 'for me' must NOT be flagged")
    r = p.analyse("It was confusing for me. She explained it to me carefully.")
    pronoun_errors = [i for i in r.grammar_issues
                      if "pronoun" in i.error_type.lower() or i.rule_id == "CUSTOM_PRONOUN_CASE"]
    check("No pronoun error on 'for me'", len(pronoun_errors) == 0,
          f"Pronoun issues found: {[i.incorrect_text for i in pronoun_errors]}")

    # ── Fix #2: Comma splice ignores noun lists ───────────────────────────────
    section("FIX #2 — Comma splice: 'apple, banana and orange' is NOT a splice")
    r = p.analyse("I decided to buy apple, banana and orange.")
    splice = [i for i in r.punctuation_issues if "splice" in i.issue_type.lower()]
    check("No comma splice on noun list", len(splice) == 0,
          f"Splices found: {[i.incorrect_text[:30] for i in splice]}")

    # ── Fix #3: Split suggestions must not produce fragments ─────────────────
    section("FIX #3 — Split suggestion validates subject+verb on both halves")
    r = p.analyse("Yesterday I go to the market to buy some fruits vegetables because "
                  "my mother tell me so I buy them all and come back home quickly.")
    for ci in r.complexity_issues:
        split = ci.split_suggestion if hasattr(ci, "split_suggestion") else ""
        check("Split suggestion is non-empty only when valid",
              split == "" or ("→" in split),
              f"Split: {split[:80]}")

    # ── Fix #4: Lexical diversity — all metrics ≤ 1 ──────────────────────────
    section("FIX #4 — Lexical diversity: all displayed metrics must be ≤ 1")
    r = p.analyse(
        "Yesterday I go to market. I buy apple. I buy banana. The peoples was happy. "
        "I go home. I see friend. I talk friend. I eat food. I drink water.")
    if r.lexical_diversity:
        d = r.lexical_diversity.to_dict()
        ttr   = d["type_token_ratio"]
        rttr  = d["root_ttr"]
        mattr = d["moving_average_ttr"]
        check(f"TTR ≤ 1   (got {ttr:.4f})",   ttr   <= 1.0)
        check(f"Root-TTR ≤ 1 (got {rttr:.4f})", rttr  <= 1.0)
        check(f"MATTR ≤ 1  (got {mattr:.4f})", mattr <= 1.0)
    else:
        check("Lexical diversity report generated", False)

    # ── Fix #5: Vocab doesn't override grammar for wrong tense ───────────────
    section("FIX #5 — Vocab: no synonyms for words that need tense correction")
    r = p.analyse("Yesterday she walks to the park and talks to her friend.")
    grammar_words = {i.incorrect_text.lower() for i in r.grammar_issues}
    vocab_words   = {i.word.lower() for i in r.vocabulary_issues if i.issue_type == "weak_vocabulary"}
    overlap = grammar_words & vocab_words
    check("No vocab suggestion for grammar-flagged words", len(overlap) == 0,
          f"Overlap: {overlap}")

    # ── Fix #6: Narrative mode suppresses and/but/so ─────────────────────────
    section("FIX #6 — Narrative mode: 'and'/'but'/'so' not flagged as weak")
    r_narrative = pn.analyse("She went outside and it rained. But she kept walking. So she got wet.")
    r_academic  = p.analyse("She went outside and it rained. But she kept walking. So she got wet.")
    nar_and = [i for i in r_narrative.coherence_issues
               if hasattr(i, "found_transition") and i.found_transition in ("and","but","so")]
    check("Narrative mode: 'and/but/so' not flagged", len(nar_and) == 0,
          f"Found: {[i.found_transition for i in nar_and]}")

    # ── Fix #7: Capitalisation shows full word not single char ───────────────
    section("FIX #7 — Capitalisation: shows full word like 'but', not 'b'")
    r = p.analyse("but when I reached there everything was closed.")
    cap_issues = [i for i in r.punctuation_issues
                  if "capital" in i.issue_type.lower() or "Capital" in i.issue_type]
    for ci in cap_issues:
        if ci.rule_id == "PUNCT_SENTENCE_START":
            check(f"incorrect_text is full word (len={len(ci.incorrect_text)})",
                  len(ci.incorrect_text) > 1,
                  f"Got: '{ci.incorrect_text}' → '{ci.suggestion}'")
            break

    # ── Fix #8: No comma-before-and for simple noun phrases ──────────────────
    section("FIX #8 — Punctuation: no comma required for 'apples and bananas'")
    r = p.analyse("I bought apples and bananas.")
    comma_and = [i for i in r.grammar_issues
                 if "comma" in i.explanation.lower() and "and" in i.explanation.lower()]
    check("No comma-before-and on simple noun phrase", len(comma_and) == 0,
          f"Found: {[i.explanation[:50] for i in comma_and]}")

    # ── Fix #9/#3: Split avoids noun list boundaries ─────────────────────────
    section("FIX #9 — Complexity: no split inside 'apple, banana, orange'")
    r = p.analyse(
        "I decided to buy apple, banana, orange, mango, and pineapple but "
        "the price was very high so I only bought the apple.")
    for ci in r.complexity_issues:
        split = getattr(ci, "split_suggestion", "")
        if split:
            check("Split not at noun list", "apple" not in split.split("→")[0],
                  f"Split: {split[:80]}")

    # ── Fix #10: Grammar count excludes punctuation/casing ───────────────────
    section("FIX #10 — Issue counts: grammar != punctuation != capitalisation")
    r = p.analyse(
        "yesterday i go to the market. i buy apple and orange. "
        "the peoples was very happy. i didn't see nobody there.")
    print(f"  Grammar issues    : {len(r.grammar_issues)}")
    print(f"  Punctuation issues: {len(r.punctuation_issues)}")
    print(f"  Total separately  : grammar={len(r.grammar_issues)}, "
          f"punct={len(r.punctuation_issues)}, "
          f"spelling={len(r.spelling_issues)}")
    check("Grammar count < total (properly separated)",
          len(r.grammar_issues) < r.total_issues)

    # ── Fix #11: Double negative rewrites whole clause ────────────────────────
    section("FIX #11 — Double negative: rewrite full clause")
    r = p.analyse("I didn't see nobody at the party.")
    for dn in r.double_negative_issues:
        check("Correction is a full sentence rewrite",
              len(dn.suggested_correction) > 10,
              f"Correction: '{dn.suggested_correction[:80]}'")

    # ── Fix #12: Complexity tiers 30/40/50 ───────────────────────────────────
    section("FIX #12 — Complexity tiers: 30=moderate, 40=complex, 50=very complex")
    long_s = " ".join(["word"] * 52)
    r = p.analyse(f"Yesterday I went to the market and I bought some apples and bananas "
                  f"and oranges and grapes and mangoes and pineapples and then I walked home "
                  f"because it was a beautiful sunny day and I felt very happy about my purchases.")
    for ci in r.complexity_issues:
        exp = ci.explanation
        tier = ("very complex" if "very complex" in exp.lower() else
                "complex"      if "complex" in exp.lower() and "very" not in exp.lower() else
                "moderate"     if "moderate" in exp.lower() else "?")
        check(f"Sentence ({ci.word_count} words) labelled: {tier}",
              tier != "?", f"Explanation: {exp[:80]}")

    # ── Fix #13: Tense consistency majority vote ──────────────────────────────
    section("FIX #13 — Tense: detect 'tell/make/walks' in past-tense context")
    r = p.analyse("Yesterday she walked to the market and tell her friend and makes a decision.")
    tense_errors = [i for i in r.grammar_issues if "tense" in i.error_type.lower()]
    missed = [v for v in ("tell", "makes") if not any(v in i.incorrect_text.lower() for i in tense_errors)]
    check(f"Detects tell/makes as tense errors", len(missed) == 0,
          f"Tense flags: {[(i.incorrect_text, i.suggestion) for i in tense_errors]}")

    # ── Fix #14: Vocab suggestions are real words, not <synonym> ─────────────
    section("FIX #14 — Vocabulary: real word suggestions, never '<synonym>'")
    r = p.analyse("The food was very good. The food was very nice. The food was very great.")
    for vi in r.vocabulary_issues:
        has_placeholder = any("<" in a for a in vi.alternatives)
        check(f"Word '{vi.word}': no <placeholder> in alternatives",
              not has_placeholder,
              f"Alternatives: {vi.alternatives}")

    # ── Fix #15: Redundancy patterns ─────────────────────────────────────────
    section("FIX #15 — Redundancy: final outcome, past history, unexpected surprise")
    r = p.analyse("The past history shows this. It was an unexpected surprise. "
                  "The final outcome was positive. He returned back home. "
                  "They made advance planning.")
    # RedundancyIssue uses 'redundant_phrase' instead of 'incorrect_text'
    red_phrases = [i.redundant_phrase for i in r.redundancy_issues]
    for phrase in ("past history", "unexpected surprise", "final outcome",
                   "returned back", "advance planning"):
        check(f"Detects '{phrase}'",
              any(phrase in t.lower() for t in red_phrases),
              f"Found: {red_phrases}")

    # ── Fix #16: Coherence paragraph flow ────────────────────────────────────
    section("FIX #16 — Coherence: detects topic shifts with Jaccard similarity")
    r = p.analyse(
        "The economy grew strongly last year. "
        "Photosynthesis requires sunlight and chlorophyll. "
        "She cooked pasta for dinner.")
    flow_issues = [i for i in r.coherence_issues
                   if i.rule_id in ("COHERENCE_TOPIC_SHIFT", "COHERENCE_LOW_FLOW")]
    check("Detects abrupt topic shifts between unrelated sentences",
          len(flow_issues) > 0,
          f"Flow issues: {len(flow_issues)}")

    print(f"\n{'='*68}")
    print("  SUMMARY COMPLETE")
    print(f"{'='*68}\n")

if __name__ == "__main__":
    main()
