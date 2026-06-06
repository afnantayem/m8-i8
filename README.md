# Module 8 Integration — RAG Service

## Overview

This project implements a Retrieval-Augmented Generation (RAG) service using Weaviate for retrieval and Google FLAN-T5 Base for answer generation. The system retrieves relevant documents from a Stack Exchange corpus using hybrid retrieval, constructs a context-aware prompt, generates an answer based only on the retrieved evidence, and evaluates the results using answer keyword recall, groundedness, and abstention metrics.

The RAG pipeline consists of:

1. Hybrid retrieval from Weaviate.
2. Prompt construction using retrieved context.
3. Answer generation with FLAN-T5 Base.
4. Evaluation on a 30-question benchmark dataset.

---

## Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

### Start Weaviate

```bash
docker ps
curl http://localhost:8080/v1/.well-known/ready
```

### Ingest the corpus

```bash
python ingest.py
```

### Run tests

```bash
pytest tests/ -v
```

---

## How to Run

Example usage:

```python
from rag_service import rag_pipeline

result = rag_pipeline(
    "How do I create a Python virtual environment?"
)

print(result["answer"])
```

Returned structure:

```python
{
    "query": "...",
    "answer": "...",
    "contexts": [...],
    "prompt": "..."
}
```

---

## Eval Output

Evaluation was run using:

```python
from rag_service import evaluate_rag

results = evaluate_rag("data/rag_eval.jsonl")
print(results)
```

Results:

```text
answer_keyword_recall_main: 0.008
borderline_abstain_rate: 0.8
mean_groundedness_main: 0.593
mean_groundedness_borderline: 0.733
```

Example per-question outputs:

High groundedness example:

```text
Question:
What is the typical structure of an Android app's storage components according to the Link2sd discussion?

Answer:
/data/data

Groundedness:
1.0
```

Low groundedness example:

```text
Question:
What does this corpus recommend for improving website loading speed?

Answer:
I don't know.

Groundedness:
0.0
```

---

## Known Limitations

1. The baseline answer keyword recall is expected to be very low with the required FLAN-T5 Base configuration and abstention prompt. The model frequently abstains even when relevant evidence exists.

2. FLAN-T5 has a limited context window, requiring retrieved passages to be truncated before generation.

3. The groundedness metric relies on token overlap and cannot detect semantic similarity or paraphrasing.

4. The stopword list is English-only and may not generalize to multilingual datasets.

5. Retrieval quality directly affects generation quality. If relevant documents are not retrieved, the model cannot generate a grounded answer.
