"""
Text Preprocessing Module
Handles sentence segmentation, tokenization, lemmatization,
POS tagging, and dependency parsing using spaCy.
"""

from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Performs all standard NLP preprocessing steps using spaCy.

    Pipeline stages:
        - Sentence segmentation
        - Tokenization
        - Lemmatization
        - Part-of-speech tagging
        - Dependency parsing
        - Named entity recognition
    """

    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Args:
            model_name: spaCy model to load. Use 'en_core_web_lg' for
                        better accuracy at the cost of memory.
        """
        try:
            import spacy
            self.nlp = spacy.load(model_name)
            logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.warning(
                f"spaCy model '{model_name}' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
            raise

    def process(self, text: str) -> "spacy.tokens.Doc":
        """
        Run the full spaCy pipeline on the input text.

        Args:
            text: Raw English text string.

        Returns:
            spaCy Doc object with full linguistic annotations.
        """
        text = text.strip()
        if not text:
            raise ValueError("Input text cannot be empty.")
        doc = self.nlp(text)
        return doc

    def get_sentences(self, doc: "spacy.tokens.Doc") -> List[str]:
        """Extract sentence strings from a processed Doc."""
        return [sent.text.strip() for sent in doc.sents]

    def get_tokens(self, doc: "spacy.tokens.Doc") -> List[Dict[str, Any]]:
        """
        Extract detailed token information.

        Returns a list of dicts with keys:
            text, lemma, pos, tag, dep, is_stop, is_punct, shape
        """
        tokens = []
        for token in doc:
            tokens.append(
                {
                    "i": token.i,
                    "text": token.text,
                    "lemma": token.lemma_,
                    "pos": token.pos_,          # coarse POS (NOUN, VERB …)
                    "tag": token.tag_,          # fine-grained POS (NNS, VBZ …)
                    "dep": token.dep_,          # dependency relation
                    "head": token.head.text,
                    "head_i": token.head.i,
                    "is_stop": token.is_stop,
                    "is_punct": token.is_punct,
                    "is_alpha": token.is_alpha,
                    "shape": token.shape_,
                    "sent_idx": list(doc.sents).index(token.sent)
                    if token.sent
                    else -1,
                }
            )
        return tokens

    def get_sentence_tokens(
        self, doc: "spacy.tokens.Doc"
    ) -> List[List[Dict[str, Any]]]:
        """
        Return tokens grouped by sentence.

        Returns:
            List of sentences, each being a list of token dicts.
        """
        result = []
        for sent in doc.sents:
            sent_tokens = []
            for token in sent:
                sent_tokens.append(
                    {
                        "i": token.i,
                        "text": token.text,
                        "lemma": token.lemma_,
                        "pos": token.pos_,
                        "tag": token.tag_,
                        "dep": token.dep_,
                        "head": token.head.text,
                        "head_i": token.head.i,
                        "head_pos": token.head.pos_,
                        "is_stop": token.is_stop,
                        "is_punct": token.is_punct,
                        "is_alpha": token.is_alpha,
                    }
                )
            result.append(sent_tokens)
        return result

    def get_noun_chunks(self, doc: "spacy.tokens.Doc") -> List[Dict[str, str]]:
        """Extract noun phrases / chunks from the document."""
        return [
            {
                "text": chunk.text,
                "root": chunk.root.text,
                "root_dep": chunk.root.dep_,
                "root_head": chunk.root.head.text,
            }
            for chunk in doc.noun_chunks
        ]

    def get_sentence_vectors(self, doc: "spacy.tokens.Doc") -> List[Dict[str, Any]]:
        """Return per-sentence vectors when available (empty vectors otherwise)."""
        vectors = []
        for sent in doc.sents:
            vectors.append(
                {
                    "vector": sent.vector,
                    "vector_norm": float(sent.vector_norm),
                }
            )
        return vectors

    def get_sentence_entities(self, doc: "spacy.tokens.Doc") -> List[List[str]]:
        """Return named entities per sentence as a list of strings."""
        sent_entities: List[List[str]] = [[] for _ in doc.sents]
        sent_list = list(doc.sents)
        for ent in doc.ents:
            for idx, sent in enumerate(sent_list):
                if ent.start >= sent.start and ent.end <= sent.end:
                    sent_entities[idx].append(ent.text)
                    break
        return sent_entities
