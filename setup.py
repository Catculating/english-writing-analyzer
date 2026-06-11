"""
setup.py — Packaging configuration for english_writing_analyzer.
"""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="english_writing_analyzer",
    version="1.0.0",
    description="NLP-based English writing analysis: grammar, spelling, vocabulary, structure, fluency.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "spacy>=3.7,<4.0",
        "pyspellchecker>=0.7.2",
        "language-tool-python>=2.7.1",
        "textstat>=0.7.3",
        "nltk>=3.8",
    ],
    extras_require={
        "transformers": [
            "transformers>=4.35.0",
            "torch>=2.0.0",
        ],
        "full": [
            "transformers>=4.35.0",
            "torch>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "writing-analyzer=english_writing_analyzer.pipeline:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Education",
        "Topic :: Text Processing :: Linguistic",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    keywords=[
        "NLP", "grammar", "spelling", "writing", "analysis",
        "LanguageTool", "spacy", "transformers", "GEC",
        "grammatical error correction", "readability",
    ],
)
