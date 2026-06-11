"""
Fluency and Naturalness Analysis Module

Evaluates how natural and fluent each sentence sounds by computing
perplexity under a causal language model (GPT-2 by default).

High perplexity → the sentence is unusual / unnatural to the model,
which often correlates with awkward phrasing or non-native constructions.

Threshold guidance (approximate, GPT-2 small):
    < 100  : Fluent
    100–200: Slightly awkward
    > 200  : Likely unnatural / problematic
"""

from typing import List, Optional
import math
import logging

from .models import FluencyIssue

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gpt2"

# Perplexity above this value triggers a fluency warning
PERPLEXITY_THRESHOLD = 150.0


class FluencyAnalyzer:
    """
    Scores sentence fluency using language-model perplexity (GPT-2).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        perplexity_threshold: float = PERPLEXITY_THRESHOLD,
    ):
        """
        Args:
            model_name:           HuggingFace model identifier.
            device:               'cpu', 'cuda', or None (auto-detect).
            perplexity_threshold: Sentences above this perplexity are flagged.
        """
        self._model = None
        self._tokenizer = None
        self._device_id = -1
        self._threshold = perplexity_threshold

        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM

            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            self._torch = torch
            self._device = torch.device(device)
            self._device_id = 0 if device == "cuda" else -1

            logger.info(f"Loading fluency model '{model_name}' on {device} …")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._model = AutoModelForCausalLM.from_pretrained(model_name)
            self._model.to(self._device)
            self._model.eval()
            logger.info("Fluency analysis model loaded.")
        except ImportError:
            logger.warning(
                "transformers / torch not installed. "
                "Fluency analysis will be disabled."
            )
        except Exception as exc:
            logger.warning(
                f"Failed to load fluency model ({exc}). "
                "Fluency analysis will be skipped."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def analyse(self, sentences: List[str]) -> List[FluencyIssue]:
        """
        Flag sentences with unusually high perplexity.

        Args:
            sentences: List of plain-text sentences.

        Returns:
            List of FluencyIssue objects for sentences above the threshold.
        """
        if not self.available:
            logger.debug("FluencyAnalyzer not available — skipping.")
            return []

        issues: List[FluencyIssue] = []

        for idx, sentence in enumerate(sentences):
            ppl = self._sentence_perplexity(sentence)
            if ppl is None:
                continue
            if ppl > self._threshold:
                issues.append(
                    FluencyIssue(
                        sentence=sentence,
                        sentence_index=idx,
                        perplexity=ppl,
                        explanation=self._make_explanation(sentence, ppl),
                    )
                )

        return issues

    def perplexity(self, sentence: str) -> Optional[float]:
        """Public helper to compute perplexity for a single sentence."""
        return self._sentence_perplexity(sentence)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sentence_perplexity(self, sentence: str) -> Optional[float]:
        """
        Compute token-level average negative log-likelihood and exponentiate
        to obtain perplexity.
        """
        if not self.available or not sentence.strip():
            return None

        try:
            import torch

            inputs = self._tokenizer(
                sentence,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(self._device)

            input_ids = inputs["input_ids"]

            with torch.no_grad():
                outputs = self._model(**inputs, labels=input_ids)
                # outputs.loss = mean cross-entropy over tokens
                loss = outputs.loss.item()

            return math.exp(loss)

        except Exception as exc:
            logger.debug(f"Perplexity computation failed: {exc}")
            return None

    def _make_explanation(self, sentence: str, ppl: float) -> str:
        severity = (
            "very unnatural" if ppl > 300
            else "somewhat unnatural" if ppl > 200
            else "slightly awkward"
        )
        return (
            f"This sentence sounds {severity} to a language model "
            f"(perplexity = {ppl:.1f}). "
            f"Consider rephrasing for improved naturalness and fluency."
        )
