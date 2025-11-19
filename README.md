# AI School Tutor RAG

RAG-powered School Q&A and tutoring API built with **FastAPI**, **FAISS**, **LangChain**, **SentenceTransformers**, and **OpenAI**.

The service lets students:
- Ask a **quick question** and get an answer.
- Run a **multi-step tutoring flow** (notes + explanation + quiz).
- Compare a **LangChain RAG pipeline** with a **custom FAISS + SentenceTransformers RAG** over the same knowledge base.

---

## 🔍 What this project does

### 1. `/ask` – Context-aware Q&A
- Uses a **local FAISS index + SentenceTransformers** to pull the most relevant notes from `knowledge/*.txt`.
- Feeds that context into **GPT-4o-mini** via OpenAI.
- Returns:
  - `answer`: final explanation to the student  
  - `latency_ms`: how long the call took  
  - `cached`: whether the answer came from the in-memory cache  

### 2. `/ask_tutored` – Full tutoring pipeline (RAG + multiple LLM calls)
For a given question, the backend:

1. Retrieves relevant documents from the knowledge base.
2. Summarises them into short **study notes**.
3. Uses the notes + question to generate a **clear explanation**.
4. Generates a **couple of quiz questions** to reinforce learning.

Returns:

```json
{
  "answer":   "...final explanation to the student...",
  "summary":  "...bullet-point study notes...",
  "quiz":     ["Question 1", "Question 2"],
  "latency_ms": 12345.67
}

{
  "answer": "...answer from LangChain RAG...",
  "latency_ms": 3325.12,
  "sources": ["doc_1", "doc_0"]
}

