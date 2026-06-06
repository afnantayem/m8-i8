"""Learner-written tests for the RAG pipeline.

Replace each `pytest.fail("Not implemented...")` body with a real test that
uses `assert` statements. The autograder includes an AST meta-check
(test_learner_tests_complete) that verifies (a) at least 3 test functions
exist, (b) each has at least 1 ast.Assert node, and (c) no `pass` body and
no `pytest.fail("Not implemented")` placeholder remain.

Hint: import the functions you want to test from rag_service. The Weaviate
service must be running locally (the autograder workflow brings it up; for
local runs, `docker run` Weaviate first and `python ingest.py`).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from rag_service import (
    retrieve,
    build_prompt,
    groundedness_score,
)

def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    results = retrieve("python virtual environment", k=5)

    assert isinstance(results, list)
    assert len(results) <= 5

    for item in results:
        assert isinstance(item, dict)
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include all context titles in the
    rendered prompt and the literal string 'Question:' before the query."""
    query = "What is Python?"

    contexts = [
        {
            "doc_id": "1",
            "title": "Python Basics",
            "answer_text": "Python is a programming language.",
        },
        {
            "doc_id": "2",
            "title": "Python History",
            "answer_text": "Python was created by Guido van Rossum.",
        },
        {
            "doc_id": "3",
            "title": "Python Uses",
            "answer_text": "Python is used for AI.",
        },
        {
            "doc_id": "4",
            "title": "Python Syntax",
            "answer_text": "Python uses indentation.",
        },
        {
            "doc_id": "5",
            "title": "Python Packages",
            "answer_text": "Packages extend functionality.",
        },
    ]

    prompt = build_prompt(query, contexts)

    assert "Answer the question using only the context." in prompt

    for i, ctx in enumerate(contexts, start=1):
        assert f"[{i}] {ctx['title']}:" in prompt

    assert f"Question: {query}" in prompt
    assert prompt.endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    contexts = [
        {"answer_text": "the quick brown fox jumps over the lazy dog"},
        {"answer_text": "python programming language"},
    ]

    score = groundedness_score(
        "xyzzy plugh quux",
        contexts,
    )

    assert score <= 0.1
