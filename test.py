from english_writing_analyzer import AnalysisPipeline

text = """My brother go to college every day, but yesterday he forget his assignment at home. He will discuss about the assignment today morning. Please do the needful and revert back."""
pipeline = AnalysisPipeline(
    fluency_model="gpt2",
    proficiency_weights={
        "grammar": 0.30,
        "vocabulary": 0.15,
        "coherence": 0.10,
        "fluency": 0.20,
        "complexity": 0.15,
        "readability": 0.10,
    },
)

import sys
# Redirect output to file with UTF-8 encoding
with open('output.txt', 'w', encoding='utf-8') as f:
    sys.stdout = f
    pipeline.analyse_and_print(text)
    sys.stdout = sys.__stdout__

print("Output saved to output.txt")

#Users\abhiu\Downloads\5_english_writing_analyzer\english_writing_analyzer\.venv-1\Scripts\activate.bat
