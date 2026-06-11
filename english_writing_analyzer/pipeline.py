"""
English Writing Analyzer — Main Pipeline v2

Pipeline architecture (3-phase):

  Phase 1 — PRE-ANALYSIS (on original text):
    1.  Preprocessing        (spaCy)
    2.  Spelling             (pyspellchecker + contraction-aware)
    3.  Vocabulary           (POS-aware context suggestions)
    4.  Redundancy           (pleonasms, wordy phrases)
    5.  Sentence Structure   (dep-parse)
    6.  Subject-Verb Agree.  (dep-parse + regex surface patterns)
    7.  Double Negatives     (regex, extended patterns)
    8.  Passive Voice        (dep-parse + active rewrite)
    9.  Sentence Complexity  (word count + clause count)
    10. Punctuation          (comma splice, Oxford comma, apostrophes, capitalisation)
    11. Coherence            (weak/missing transitions, abrupt shifts)
    12. Fluency              (GPT-2 perplexity — optional)
    13. Readability          (textstat)
    14. Lexical Diversity    (TTR, MATTR, diversity label)

  Phase 2 — GRAMMAR CORRECTION:
    15. Grammar Correction   (finetuned T5 model)

  Phase 3 — POST-ANALYSIS (on corrected text):
    16. Re-run all non-grammar detectors/analyzers on corrected text
    17. Grammar Detection    (LanguageTool — on corrected text)
    18. Writing Summary      (overall assessment + recommendations)
"""

import logging
from typing import Optional
import sys

# ensure console output uses UTF-8 where possible (avoids Windows cp1252 errors)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


from .models import AnalysisReport
from .preprocessor import TextPreprocessor
from .spell_checker import SpellChecker
from .grammar_detector import GrammarDetector
from .grammar_corrector import GrammarCorrector
from .vocabulary_analyzer import VocabularyAnalyzer
from .redundancy_detector import RedundancyDetector
from .sentence_analyzer import SentenceStructureAnalyzer
from .subject_verb_checker import SubjectVerbChecker
from .double_negative_detector import DoubleNegativeDetector, _patch_detector
from .passive_voice_detector import PassiveVoiceDetector
from .complexity_detector import SentenceComplexityDetector
from .punctuation_analyzer import PunctuationAnalyzer
from .indianism_detector import IndianismDetector
from .coherence_analyzer import CoherenceAnalyzer
from .fluency_analyzer import FluencyAnalyzer
from .readability_analyzer import ReadabilityAnalyzer
from .lexical_diversity import LexicalDiversityAnalyzer
from .writing_summary import WritingSummaryGenerator

logger = logging.getLogger(__name__)


def _is_style_issue(issue) -> bool:
    et = getattr(issue, "error_type", "").lower()
    return any(
        key in et
        for key in (
            "style",
            "redundancy",
            "non-standard",
            "confused words",
            "informal",
        )
    )


class AnalysisPipeline:
    """
    Full NLP writing-analysis pipeline.

    Parameters
    ----------
    spacy_model : str
        spaCy model (default: 'en_core_web_sm').
    grammar_correction_model : str | None
        HuggingFace model for grammar correction (optional, ~850 MB download).
    fluency_model : str | None
        HuggingFace causal-LM for perplexity scoring (optional, ~500 MB).
    language : str
        LanguageTool language code.
    perplexity_threshold : float
        Sentences above this perplexity are flagged as disfluent.
    verbose : bool
        Enable DEBUG logging.
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        grammar_correction_model: Optional[str] = "__default_finetuned__",
        fluency_model: Optional[str] = None,
        language: str = "en-US",
        perplexity_threshold: float = 150.0,
        writing_mode: str = "academic",
        proficiency_weights: Optional[dict] = None,
        verbose: bool = False,
    ):
        """
        writing_mode: "academic" — flags weak transitions like and/but.
                      "narrative" — allows simple connectors in story-style text.
        """
        log_level = logging.DEBUG if verbose else logging.INFO
        logging.basicConfig(
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            level=log_level,
        )
        logger.info("Initialising English Writing Analyzer v2 …")

        # ── Always-on modules ─────────────────────────────────────────────────
        self.preprocessor        = TextPreprocessor(model_name=spacy_model)
        self.spell_checker       = SpellChecker()
        self.grammar_det         = GrammarDetector(language=language)
        self.vocab_analyzer      = VocabularyAnalyzer()
        self.redundancy_det      = RedundancyDetector()
        self.struct_analyzer     = SentenceStructureAnalyzer()
        self.sva_checker         = SubjectVerbChecker()
        self.double_neg_detector = _patch_detector(DoubleNegativeDetector())
        self.passive_detector    = PassiveVoiceDetector()
        self.complexity_detector = SentenceComplexityDetector()
        self.punct_analyzer      = PunctuationAnalyzer()
        self.indianism_detector  = IndianismDetector()
        self.coherence_analyzer  = CoherenceAnalyzer(mode=writing_mode)
        self.readability         = ReadabilityAnalyzer()
        self.lexical_div         = LexicalDiversityAnalyzer()
        self.summary_gen         = WritingSummaryGenerator(proficiency_weights=proficiency_weights)

        # ── Optional transformer models ───────────────────────────────────────
        if grammar_correction_model == "__default_finetuned__":
            import os
            grammar_correction_model = os.path.join(
                os.path.dirname(__file__), "my_finetuned_t5"
            )
        self.corrector = (
            GrammarCorrector(model_name=grammar_correction_model)
            if grammar_correction_model else None
        )
        self.fluency = (
            FluencyAnalyzer(model_name=fluency_model, perplexity_threshold=perplexity_threshold)
            if fluency_model else None
        )

        logger.info("Pipeline v2 ready.")

    # ── Public API ────────────────────────────────────────────────────────────

    def analyse(self, text: str) -> AnalysisReport:
        if not text or not text.strip():
            raise ValueError("Input text must not be empty.")

        logger.info(f"Analysing {len(text)} chars …")

        # ══════════════════════════════════════════════════════════════════════
        # Phase 1 — PRE-ANALYSIS on original text
        # ══════════════════════════════════════════════════════════════════════
        logger.info("Phase 1: Pre-analysis on original text …")

        doc       = self.preprocessor.process(text)
        sentences = self.preprocessor.get_sentences(doc)
        sent_toks = self.preprocessor.get_sentence_tokens(doc)
        sent_vecs = self.preprocessor.get_sentence_vectors(doc)
        sent_ents = self.preprocessor.get_sentence_entities(doc)
        logger.debug(f"{len(sentences)} sentence(s) detected.")

        pre_results = self._run_non_grammar_analysis(text, sentences, sent_toks, sent_vecs)

        # Apply spelling corrections to produce a cleaned text for T5
        spelling_fixed_sents = list(sentences)
        for issue in pre_results["spelling"]:
            if issue.suggestions:
                best = issue.suggestions[0]
                import re as _re
                pat = _re.compile(r"\b" + _re.escape(issue.misspelled_word) + r"\b", _re.IGNORECASE)
                spelling_fixed_sents[issue.sentence_index] = pat.sub(
                    best, spelling_fixed_sents[issue.sentence_index], count=1
                )

        # ══════════════════════════════════════════════════════════════════════
        # Phase 2 — GRAMMAR CORRECTION (finetuned T5)
        # ══════════════════════════════════════════════════════════════════════
        corrected_sentences = []
        corrected_text = text
        if self.corrector and self.corrector.available:
            logger.info("Phase 2: Grammar correction (finetuned T5) …")
            corrected_sentences = self.corrector.correct(spelling_fixed_sents, preserve_entities=sent_ents)

            # Replace the "original" field with the actual user-prompted sentence
            for cs in corrected_sentences:
                cs.original = sentences[cs.sentence_index]

            # Build corrected full text from corrections
            if corrected_sentences:
                corrected_sents = list(spelling_fixed_sents)  # start from spelling-fixed
                for cs in corrected_sentences:
                    corrected_sents[cs.sentence_index] = cs.corrected
                corrected_text = " ".join(corrected_sents)
            else:
                # T5 made no grammar changes, but spelling was fixed
                corrected_text = " ".join(spelling_fixed_sents)
            logger.info(f"Corrected text: {corrected_text}")

        # ══════════════════════════════════════════════════════════════════════
        # Phase 3 — POST-ANALYSIS on corrected text
        # ══════════════════════════════════════════════════════════════════════
        if corrected_text != text:
            logger.info("Phase 3: Post-analysis on corrected text …")
            post_doc       = self.preprocessor.process(corrected_text)
            post_sentences = self.preprocessor.get_sentences(post_doc)
            post_sent_toks = self.preprocessor.get_sentence_tokens(post_doc)
            post_sent_vecs = self.preprocessor.get_sentence_vectors(post_doc)

            post_results = self._run_non_grammar_analysis(
                corrected_text, post_sentences, post_sent_toks, post_sent_vecs
            )

            # Grammar detection on corrected text
            logger.info("Grammar detection (on corrected text) …")
            grammar_issues = self.grammar_det.check(post_sentences, post_sent_toks)

            # Use post-analysis results for the final report
            final_results = post_results
            final_sentences = post_sentences
        else:
            logger.info("No corrections made — using pre-analysis results.")
            # Grammar detection on original text
            logger.info("Grammar detection …")
            grammar_issues = self.grammar_det.check(sentences, sent_toks)

            final_results = pre_results
            final_sentences = sentences

        # ── Build report ──────────────────────────────────────────────────────
        style_issues = [i for i in grammar_issues if _is_style_issue(i)]
        core_grammar_issues = [i for i in grammar_issues if not _is_style_issue(i)]

        total_issues = (
            len(final_results["spelling"]) + len(core_grammar_issues)
            + len(final_results["vocab"]) + len(final_results["redundancy"])
            + len(final_results["struct"]) + len(final_results["sva"])
            + len(final_results["double_neg"]) + len(final_results["passive"])
            + len(final_results["complexity"]) + len(final_results["punct"])
            + len(final_results["indianism"])
            + len(final_results["coherence"]) + len(final_results["fluency"])
        )

        report = AnalysisReport(
            input_text=text,
            sentences=final_sentences,
            spelling_issues=final_results["spelling"],
            grammar_issues=grammar_issues,
            vocabulary_issues=final_results["vocab"],
            redundancy_issues=final_results["redundancy"],
            structure_issues=final_results["struct"],
            subject_verb_issues=final_results["sva"],
            double_negative_issues=final_results["double_neg"],
            passive_voice_issues=final_results["passive"],
            complexity_issues=final_results["complexity"],
            punctuation_issues=final_results["punct"],
            indianism_issues=final_results["indianism"],
            coherence_issues=final_results["coherence"],
            fluency_issues=final_results["fluency"],
            readability=final_results["readability"],
            lexical_diversity=final_results["lex_div"],
            corrected_sentences=corrected_sentences,
            avg_perplexity=final_results.get("avg_perplexity"),
            total_issues=total_issues,
        )

        # Writing Summary
        logger.info("Generating writing summary …")
        report.writing_summary = self.summary_gen.generate(report)

        logger.info(f"Done. {total_issues} issue(s) detected.")
        return report

    # ── Helper: run all non-grammar analyzers/detectors ───────────────────

    def _run_non_grammar_analysis(self, text, sentences, sent_toks, sent_vecs):
        """Run all analyzers and detectors except grammar detection/correction."""

        logger.info("Spelling …")
        spelling_issues = self.spell_checker.check(sentences, sent_toks)

        logger.info("Vocabulary …")
        vocab_issues = self.vocab_analyzer.analyse(sentences, sent_toks, set())

        logger.info("Redundancy …")
        redundancy_issues = self.redundancy_det.detect(sentences)

        logger.info("Sentence structure …")
        struct_issues = self.struct_analyzer.analyse(sentences, sent_toks)

        logger.info("Subject-verb agreement …")
        sva_issues = self.sva_checker.check(sentences, sent_toks)

        logger.info("Double negatives …")
        double_neg_issues = self.double_neg_detector.detect(sentences)

        logger.info("Passive voice …")
        passive_issues = self.passive_detector.detect(sentences, sent_toks)

        logger.info("Complexity …")
        complexity_issues = self.complexity_detector.detect(sentences, sent_toks)

        logger.info("Punctuation …")
        punct_issues = self.punct_analyzer.analyse(sentences, sent_toks)

        logger.info("Indianism …")
        indianism_issues = self.indianism_detector.detect(sentences)

        logger.info("Coherence …")
        coherence_issues = self.coherence_analyzer.analyse(sentences, sent_toks, sent_vecs)

        fluency_issues = []
        avg_perplexity = None
        if self.fluency and self.fluency.available:
            logger.info("Fluency …")
            fluency_issues = self.fluency.analyse(sentences)
            # Compute average perplexity across ALL sentences for proficiency
            ppls = [p for s in sentences if (p := self.fluency.perplexity(s)) is not None]
            if ppls:
                avg_perplexity = sum(ppls) / len(ppls)

        logger.info("Readability …")
        readability_report = self.readability.analyse(text)

        logger.info("Lexical diversity …")
        lex_div_report = self.lexical_div.analyse(text, sent_toks)

        return {
            "spelling": spelling_issues,
            "vocab": vocab_issues,
            "redundancy": redundancy_issues,
            "struct": struct_issues,
            "sva": sva_issues,
            "double_neg": double_neg_issues,
            "passive": passive_issues,
            "complexity": complexity_issues,
            "punct": punct_issues,
            "indianism": indianism_issues,
            "coherence": coherence_issues,
            "fluency": fluency_issues,
            "avg_perplexity": avg_perplexity,
            "readability": readability_report,
            "lex_div": lex_div_report,
        }

    def analyse_and_print(self, text: str) -> AnalysisReport:
        report = self.analyse(text)
        _print_report(report)
        return report


# ── Pretty printer ────────────────────────────────────────────────────────────

def _section(title: str, count: int) -> str:
    # ASCII-only separators for portability
    return f"\n{'-'*70}\n  {title} ({count})\n{'-'*70}"


def _print_report(report: AnalysisReport) -> None:
    SEP = "=" * 70

    # ── Writing Summary first ──────────────────────────────────────────────
    if report.writing_summary:
        print()
        for line in report.writing_summary.to_display_lines():
            print(line)

    print(f"\n{SEP}")
    print("  ENGLISH WRITING ANALYZER - DETAILED REPORT  v2")
    print(SEP)
    print(f"\nINPUT TEXT:\n  {report.input_text}\n")
    print(f"SENTENCES    : {len(report.sentences)}")
    print(f"TOTAL ISSUES : {report.total_issues}")
    # Fix #10: show per-category counts so no single inflated number misleads
    _cats = [
        ("  Spelling",          len(report.spelling_issues)),
        ("  Grammar",           len([i for i in report.grammar_issues if not _is_style_issue(i)])),
        ("  Style Suggestions", len([i for i in report.grammar_issues if _is_style_issue(i)])),
        ("  Subject-Verb Agr.", len(report.subject_verb_issues)),
        ("  Vocab/Style",       len(report.vocabulary_issues)),
        ("  Redundancy",        len(report.redundancy_issues)),
        ("  Double Negatives",  len(report.double_negative_issues)),
        ("  Passive Voice",     len(report.passive_voice_issues)),
        ("  Complexity",        len(report.complexity_issues)),
        ("  Punctuation",       len(report.punctuation_issues)),
        ("  Indianisms",        len(report.indianism_issues)),
        ("  Coherence",         len(report.coherence_issues)),
    ]
    for _cat, _cnt in _cats:
        if _cnt:
            print(f"{_cat:<26}: {_cnt}")
    # Fix #10: per-category breakdown to avoid inflated single counts
    cats = [
        ("  Spelling",         len(report.spelling_issues)),
        ("  Grammar",          len([i for i in report.grammar_issues if not _is_style_issue(i)])),
        ("  Style Suggestions", len([i for i in report.grammar_issues if _is_style_issue(i)])),
        ("  Subject-Verb",     len(report.subject_verb_issues)),
        ("  Vocab/Style",      len(report.vocabulary_issues)),
        ("  Redundancy",       len(report.redundancy_issues)),
        ("  Double Negatives", len(report.double_negative_issues)),
        ("  Passive Voice",    len(report.passive_voice_issues)),
        ("  Complexity",       len(report.complexity_issues)),
        ("  Punctuation",      len(report.punctuation_issues)),
        ("  Indianisms",       len(report.indianism_issues)),
        ("  Coherence",        len(report.coherence_issues)),
    ]
    for cat, cnt in cats:
        if cnt: print(f"  {cat:<22}: {cnt}")

    # ── Spelling ──────────────────────────────────────────────────────────
    if report.spelling_issues:
        print(_section("SPELLING ERRORS", len(report.spelling_issues)))
        for i, issue in enumerate(report.spelling_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Misspelled : \"{d['misspelled_word']}\"")
            print(f"     Suggest    : {', '.join(d['suggestions'])}")
            print(f"     Sentence   : #{d['sentence_index']+1}")

    # ── Grammar ───────────────────────────────────────────────────────────
    core_grammar = [i for i in report.grammar_issues if not _is_style_issue(i)]
    style_grammar = [i for i in report.grammar_issues if _is_style_issue(i)]

    if core_grammar:
        print(_section("GRAMMAR ISSUES", len(core_grammar)))
        for i, issue in enumerate(core_grammar, 1):
            d = issue.to_dict()
            print(f"\n  {i}. [{d['error_type']}]")
            print(f"     Incorrect  : \"{d['incorrect_text']}\"")
            print(f"     Suggestion : \"{d['suggestion']}\"")
            print(f"     Explain    : {d['explanation']}")
            print(f"     Sentence   : #{d['sentence_index']+1}")

    if style_grammar:
        print(_section("STYLE SUGGESTIONS", len(style_grammar)))
        for i, issue in enumerate(style_grammar, 1):
            d = issue.to_dict()
            print(f"\n  {i}. [{d['error_type']}]")
            print(f"     Found     : \"{d['incorrect_text']}\"")
            print(f"     Suggest   : \"{d['suggestion']}\"")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Subject-Verb Agreement ────────────────────────────────────────────
    if report.subject_verb_issues:
        print(_section("SUBJECT-VERB AGREEMENT", len(report.subject_verb_issues)))
        for i, issue in enumerate(report.subject_verb_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Subject   : \"{d['subject']}\"")
            print(f"     Wrong Verb : \"{d['incorrect_verb']}\"")
            print(f"     Should Be  : \"{d['suggested_verb']}\"")
            print(f"     Explain    : {d['explanation']}")
            print(f"     Sentence   : #{d['sentence_index']+1}")

    # ── Redundancy ────────────────────────────────────────────────────────
    if report.redundancy_issues:
        print(_section("REDUNDANCY / WORDINESS", len(report.redundancy_issues)))
        for i, issue in enumerate(report.redundancy_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Phrase    : \"{d['redundant_phrase']}\"")
            print(f"     Replace With: \"{d['concise_form']}\"")
            print(f"     Explain    : {d['explanation']}")
            print(f"     Sentence   : #{d['sentence_index']+1}")

    # ── Double Negatives ──────────────────────────────────────────────────
    if report.double_negative_issues:
        print(_section("DOUBLE NEGATIVES", len(report.double_negative_issues)))
        for i, issue in enumerate(report.double_negative_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Neg 1     : \"{d['first_negation']}\"")
            print(f"     Neg 2     : \"{d['second_negation']}\"")
            print(f"     Corrected : {d['suggested_correction']}")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Passive Voice ─────────────────────────────────────────────────────
    if report.passive_voice_issues:
        print(_section("PASSIVE VOICE", len(report.passive_voice_issues)))
        for i, issue in enumerate(report.passive_voice_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Passive  : \"{d['passive_phrase']}\"")
            print(f"     Subject   : \"{d['grammatical_subject']}\"")
            print(f"     Agent     : \"{d['agent']}\"")
            print(f"     Active    : {d['active_suggestion']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Complexity ────────────────────────────────────────────────────────
    if report.complexity_issues:
        print(_section("SENTENCE COMPLEXITY", len(report.complexity_issues)))
        for i, issue in enumerate(report.complexity_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Words    : {d['word_count']}   Clauses: {d['clause_count']}")
            print(f"     Triggers  : {', '.join(d['triggers'])}")
            if d['split_suggestion']:
                print(f"     Split     : {d['split_suggestion']}")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Vocabulary ────────────────────────────────────────────────────────
    if report.vocabulary_issues:
        print(_section("VOCABULARY ISSUES", len(report.vocabulary_issues)))
        for i, issue in enumerate(report.vocabulary_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. {d['error_type']}")
            print(f"     Word      : \"{d['word']}\" (POS: {d.get('pos_context','?')})")
            suggest = ", ".join(d["alternatives"]) if d["alternatives"] else "(no safe alternatives)"
            print(f"     Suggest   : {suggest}")
            print(f"     Explain   : {d['explanation']}")

    # ── Punctuation ───────────────────────────────────────────────────────
    if report.punctuation_issues:
        print(_section("PUNCTUATION ISSUES", len(report.punctuation_issues)))
        for i, issue in enumerate(report.punctuation_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. [{d['error_type']}]")
            print(f"     Found     : \"{d['incorrect_text']}\"")
            print(f"     Suggest   : \"{d['suggestion']}\"")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Indianisms ────────────────────────────────────────────────────────
    if report.indianism_issues:
        print(_section("INDIANISMS", len(report.indianism_issues)))
        for i, issue in enumerate(report.indianism_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. [{d['error_type']}]")
            print(f"     Found     : \"{d['indianism_phrase']}\"")
            print(f"     Suggest   : \"{d['suggestion']}\"")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Structure ─────────────────────────────────────────────────────────
    if report.structure_issues:
        print(_section("SENTENCE STRUCTURE", len(report.structure_issues)))
        for i, issue in enumerate(report.structure_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. {d['error_type']}")
            print(f"     Sentence  : \"{d['sentence']}\"")
            print(f"     Explain   : {d['explanation']}")

    # ── Coherence ─────────────────────────────────────────────────────────
    if report.coherence_issues:
        print(_section("COHERENCE & TRANSITIONS", len(report.coherence_issues)))
        for i, issue in enumerate(report.coherence_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. {d['error_type']}")
            if d['found_transition']:
                print(f"     Found     : \"{d['found_transition']}\"")
            print(f"     Suggest   : {', '.join(d['suggested_alternatives'][:3])}")
            print(f"     Explain   : {d['explanation']}")
            print(f"     Sentence  : #{d['sentence_index']+1}")

    # ── Fluency ───────────────────────────────────────────────────────────
    if report.fluency_issues:
        print(_section("FLUENCY ISSUES", len(report.fluency_issues)))
        for i, issue in enumerate(report.fluency_issues, 1):
            d = issue.to_dict()
            print(f"\n  {i}. Perplexity: {d['perplexity_score']}")
            print(f"     Sentence  : \"{d['sentence']}\"")
            print(f"     Explain   : {d['explanation']}")

    # ── Corrected Sentences ───────────────────────────────────────────────
    if report.corrected_sentences:
        print(_section("CORRECTED SENTENCES", len(report.corrected_sentences)))
        for cs in report.corrected_sentences:
            d = cs.to_dict()
            print(f"\n  Sentence #{d['sentence_index']+1}")
            print(f"  Original  : {d['original']}")
            print(f"  Corrected : {d['corrected']}")

    # ── Lexical Diversity ─────────────────────────────────────────────────
    if report.lexical_diversity:
        print(f"\n{'─'*70}")
        print("  LEXICAL DIVERSITY")
        print(f"{'─'*70}")
        ld = report.lexical_diversity.to_dict()
        print(f"  Total Words              : {ld['total_words']}")
        print(f"  Unique Words             : {ld['unique_words']}")
        print(f"  Type-Token Ratio (TTR)   : {ld['type_token_ratio']:.4f}   [0–1: unique/total]")
        print(f"  Root-TTR (norm, 0–1)     : {ld['root_ttr']:.4f}   [0–1: bounded]")
        print(f"  Moving-Average TTR       : {ld['moving_average_ttr']:.4f}   [0–1]")
        print(f"  Vocabulary Richness Score: {ld['vocabulary_richness_score']:.1f}/100")
        print(f"  Vocabulary Diversity     : {ld['vocabulary_diversity']}")

    # ── Readability ───────────────────────────────────────────────────────
    if report.readability:
        rd = report.readability.to_dict()
        print(f"\n{'─'*70}")
        print("  READABILITY METRICS")
        print(f"{'─'*70}")
        print(f"  Flesch Reading Ease      : {rd['flesch_reading_ease']} ({rd['flesch_reading_ease_label']})")
        print(f"  Flesch-Kincaid Grade     : {rd['flesch_kincaid_grade_level']}")
        print(f"  Gunning Fog Index        : {rd['gunning_fog_index']}")
        print(f"  SMOG Index               : {rd['smog_index']}")
        print(f"  Automated Readability Idx: {rd['automated_readability_index']}")
        print(f"  Avg Sentence Length      : {rd['avg_sentence_length_words']} words")
        print(f"  Avg Syllables / Word     : {rd['avg_syllables_per_word']}")

    print(f"\n{SEP}\n")
