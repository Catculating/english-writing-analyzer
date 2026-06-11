"""
Grammar Correction Module

Uses a fine-tuned T5 sequence-to-sequence transformer model to generate
corrected versions of grammatically erroneous sentences.

Default model: local fine-tuned T5 at english_writing_analyzer/my_finetuned_t5
Fallback      : vennify/t5-base-grammar-correction (HuggingFace)

The module is designed to be OPTIONAL — if the model cannot be loaded
(e.g. no internet or insufficient VRAM), the pipeline continues without
grammar correction suggestions.
"""

from typing import List, Optional
import logging
import os
import re

from .models import CorrectedSentence

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "my_finetuned_t5")


class GrammarCorrector:
    """
    Generates corrected versions of sentences using a T5-based grammar correction model.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        max_length: int = 128,
        num_beams: int = 5,
    ):
        """
        Args:
            model_name:  HuggingFace model identifier.
            device:      'cpu', 'cuda', or None (auto-detect).
            max_length:  Maximum token length for generated output.
            num_beams:   Beam search width.
        """

        self._tokenizer = None
        self._model = None
        self._device = None
        self._max_length = max_length
        self._num_beams = num_beams

        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            import torch

            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(
                f"Loading grammar correction model '{model_name}' on device {device} …"
            )

            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

            self._model.to(device)
            self._model.eval()

            self._device = device

            logger.info("Grammar correction model loaded successfully.")

        except Exception as exc:
            logger.warning(
                f"Failed to load grammar correction model ({exc}). "
                "Correction step will be skipped."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        """True if the correction model is loaded and ready."""
        return self._model is not None and self._tokenizer is not None

    def correct(
        self,
        sentences: List[str],
        preserve_entities: Optional[List[List[str]]] = None,
    ) -> List[CorrectedSentence]:
        """
        Generate corrected versions for a list of sentences.

        Args:
            sentences: List of plain-text sentences.

        Returns:
            List of CorrectedSentence objects (only changed sentences included).
        """

        if not self.available:
            logger.debug("GrammarCorrector not available — skipping correction.")
            return []

        results: List[CorrectedSentence] = []

        for idx, sentence in enumerate(sentences):
            corrected = self._correct_single(sentence)
            entities = preserve_entities[idx] if preserve_entities and idx < len(preserve_entities) else None
            corrected = self._postprocess_corrected(corrected, sentence, entities)

            if corrected and corrected.strip() != sentence.strip():
                results.append(
                    CorrectedSentence(
                        original=sentence,
                        corrected=corrected,
                        sentence_index=idx,
                    )
                )

        return results

    def _postprocess_corrected(
        self,
        corrected: Optional[str],
        original: str,
        entities: Optional[List[str]] = None,
    ) -> Optional[str]:
        if corrected is None:
            return corrected

        # Fix spacing artifacts around punctuation
        corrected = re.sub(r"\s+([,.;:!?])", r"\1", corrected)
        corrected = re.sub(r"\s{2,}", " ", corrected).strip()

        # Preserve acronyms (ALLCAPS tokens) from the original sentence
        acronyms = re.findall(r"\b[A-Z]{2,}\b", original)
        for acro in acronyms:
            corrected = re.sub(rf"\b{re.escape(acro)}\b", acro, corrected, flags=re.IGNORECASE)

        # Preserve named entities by case when possible
        if entities:
            for ent in sorted(set(entities), key=len, reverse=True):
                corrected = re.sub(rf"\b{re.escape(ent)}\b", ent, corrected, flags=re.IGNORECASE)

        return corrected

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _correct_single(self, sentence: str) -> Optional[str]:
        """Run the correction model on a single sentence."""

        if not self.available:
            return sentence

        try:
            import torch

            prompt = f"grammar: {sentence}"

            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_length=self._max_length,
                    num_beams=self._num_beams,
                    early_stopping=True,
                )

            corrected = self._tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
            )

            return corrected

        except Exception as exc:
            logger.warning(
                f"Correction failed for sentence: '{sentence}'. Error: {exc}"
            )
            return sentence