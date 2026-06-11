import re
from typing import List
from .models import IndianismIssue

class IndianismDetector:
    """
    Detects common Indianisms in text.
    """
    def __init__(self):
        # A simple dictionary mapping Indianisms to standard English alternatives
        self.indianisms = {
            r"\bdo the needful\b": "take the necessary action",
            r"\brevert back\b": "reply / revert",
            r"\bdiscuss about\b": "discuss",
            r"\bprepone\b": "advance / bring forward",
            r"\bpassed out\b": "graduated",
            r"\bgood name\b": "first name / name",
            r"\bout of station\b": "out of town",
            r"\bcousin brother\b": "cousin",
            r"\bcousin sister\b": "cousin",
            r"\btoday morning\b": "this morning",
            r"\byesterday night\b": "last night",
            r"\bupdation\b": "update",
            r"\byears back\b": "years ago",
            r"\bkindly revert\b": "please reply",
            r"\bonly\b(?=\s*(?:,|\.|$))": "itself / alone (or remove 'only' if used for emphasis)", # e.g. "We are arriving today only."
        }
        
    def detect(self, sentences: List[str]) -> List[IndianismIssue]:
        issues = []
        for i, sentence in enumerate(sentences):
            lower_sentence = sentence.lower()
            for pattern, suggestion in self.indianisms.items():
                for match in re.finditer(pattern, lower_sentence):
                    phrase = match.group()
                    issues.append(
                        IndianismIssue(
                            sentence=sentence,
                            sentence_index=i,
                            indianism_phrase=phrase,
                            suggestion=suggestion,
                            explanation=f'"{phrase}" is a common Indianism. Consider using "{suggestion}" instead.'
                        )
                    )
        return issues
