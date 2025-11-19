import os
import time

# Simple in-memory cache: { question: answer }
CACHE: dict[str, str] = {}

from langchain_community.vectorstores import FAISS as LCFAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from typing import List  # optional; list[str] works in 3.9+ but this is fine too

# Load env variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY is not set in .env")

client = OpenAI(api_key=api_key)

# ----- FastAPI app -----
app = FastAPI(
    title="School Q&A Bot",
    description="Simple API that uses an LLM to answer school questions.",
    version="1.0.0",
)

@app.get("/")
async def root():
    return {"message": "School Q&A Bot API. Go to /docs to use the UI."}

# ----- Request & Response Schemas -----
class QuestionRequest(BaseModel):
    question: str

class AnswerResponse(BaseModel):
    answer: str
    latency_ms: float
    cached: bool

def retrieve_relevant_docs(query: str, top_k=2) -> list[str]:
    query_embedding = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(query_embedding, top_k)
    results = [docs[i] for i in indices[0]]
    return results

def summarize_context(context_text: str) -> str:
    """
    Step 1: Summarize retrieved documents into a short study note.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=200,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a tutor creating concise study notes for students. "
                    "Summarize the given context into 3-5 bullet points."
                ),
            },
            {"role": "user", "content": context_text},
        ],
    )
    return response.choices[0].message.content


def generate_final_answer(question: str, summary: str) -> str:
    """
    Step 2: Use the summary + question to give a clear explanation.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.35,
        max_tokens=220,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a friendly school tutor. Use the provided notes to "
                    "answer the student's question clearly, with one simple example."
                ),
            },
            {
                "role": "user",
                "content": f"Notes:\n{summary}\n\nQuestion:\n{question}",
            },
        ],
    )
    return response.choices[0].message.content


def generate_quiz(question: str, answer: str) -> list[str]:
    """
    Step 3: Generate 2 quick quiz questions for reinforcement.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.6,
        max_tokens=160,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a tutor. Based on the given explanation, create 2 simple "
                    "quiz questions (no answers) to help the student practice."
                ),
            },
            {
                "role": "user",
                "content": f"Original question: {question}\n\nExplanation:\n{answer}",
            },
        ],
    )
    quiz_text = response.choices[0].message.content
    # Return as list of lines
    return [q.strip() for q in quiz_text.split("\n") if q.strip()]

def run_tutoring_pipeline(question: str) -> dict:
    """
    Orchestrates the full multi-step flow:
    1) Retrieve context
    2) Summarize it
    3) Generate final explanation
    4) Generate follow-up quiz questions
    """
    start = time.time()

    # 1) Retrieve docs (RAG)
    retrieved_docs = retrieve_relevant_docs(question, top_k=2)
    context_text = "\n\n---\n\n".join(retrieved_docs)

    # 2) Summarize context
    summary = summarize_context(context_text)

    # 3) Generate final answer
    final_answer = generate_final_answer(question, summary)

    # 4) Generate quiz questions
    quiz = generate_quiz(question, final_answer)

    total_latency_ms = (time.time() - start) * 1000

    return {
        "answer": final_answer,
        "summary": summary,
        "quiz": quiz,
        "latency_ms": total_latency_ms,
    }

def ask_llm(question: str) -> tuple[str, float]:
    start = time.time()

    # Step 1: retrieve relevant knowledge
    retrieved_context = retrieve_relevant_docs(question, top_k=2)
    context_text = "\n\n---\n".join(retrieved_context)

    # Step 2: LLM call with context
    system_prompt = (
        "You are a tutor. Use the provided context to answer the student's question. "
        "If the context is not helpful, answer normally.\n\n"
        f"Context:\n{context_text}\n\n"
    )

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=250,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
    )

    answer = response.choices[0].message.content
    latency_ms = (time.time() - start) * 1000
    return answer, latency_ms

import glob
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ============================================================
#  Load & embed documents once (manual RAG + LangChain shared)
# ============================================================

DOCS_DIR = "knowledge"

# 1) Load all .txt files into a list of strings
docs: list[str] = []
for path in glob.glob(f"{DOCS_DIR}/*.txt"):
    with open(path, "r") as f:
        docs.append(f.read())

# 2) Manual RAG embedding (sentence-transformers + FAISS)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

doc_embeddings = embedder.encode(docs, convert_to_numpy=True)

# Create FAISS index for vector search
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

# 3) LangChain RAG setup (reuses the same docs list)

# Turn docs into (text, metadata)
import glob
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ============================================================
#  Load & embed documents once (manual RAG + LangChain shared)
# ============================================================

DOCS_DIR = "knowledge"

# 1) Load all .txt files into a list of strings
docs: list[str] = []
for path in glob.glob(f"{DOCS_DIR}/*.txt"):
    with open(path, "r") as f:
        docs.append(f.read())

# 2) Manual RAG embedding (sentence-transformers + FAISS)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

doc_embeddings = embedder.encode(docs, convert_to_numpy=True)

# Create FAISS index for vector search
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

# 3) LangChain RAG setup (reuses the same docs list)

# Turn docs into (text, metadata)
lc_texts = docs
lc_metadatas = [{"source": f"doc_{i}"} for i in range(len(lc_texts))]

# LangChain embeddings backed by OpenAI
lc_embeddings = OpenAIEmbeddings(openai_api_key=api_key)

# Build LangChain FAISS vector store
lc_vectorstore = LCFAISS.from_texts(
    texts=lc_texts,
    embedding=lc_embeddings,
    metadatas=lc_metadatas,
)

# Create a retriever
lc_retriever = lc_vectorstore.as_retriever(search_kwargs={"k": 2})

# LLM for LangChain
lc_llm = ChatOpenAI(
    openai_api_key=api_key,
    model="gpt-4o-mini",
    temperature=0.3,
)

# RetrievalQA chain: question -> retrieve -> LLM
lc_qa_chain = RetrievalQA.from_chain_type(
    llm=lc_llm,
    chain_type="stuff",
    retriever=lc_retriever,
    return_source_documents=True,
)

# ----- API Endpoint -----
@app.post("/ask", response_model=AnswerResponse)
async def ask_endpoint(payload: QuestionRequest):
    question = payload.question.strip()

    # 1) Check cache first
    if question in CACHE:
        return AnswerResponse(
            answer=CACHE[question],
            latency_ms=0.5,
            cached=True,
        )

    # 2) If not cached, call the LLM
    try:
        answer, latency_ms = ask_llm(question)
        CACHE[question] = answer
        return AnswerResponse(
            answer=answer,
            latency_ms=latency_ms,
            cached=False,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ----- Orchestrated Tutoring Endpoint -----
class TutoredResponse(BaseModel):
    answer: str
    summary: str
    quiz: List[str]      # or list[str] on 3.9+
    latency_ms: float

class LangchainAnswerResponse(BaseModel):
    answer: str
    latency_ms: float
    sources: list[str]

@app.post("/ask_tutored", response_model=TutoredResponse)
async def ask_tutored(payload: QuestionRequest):
    """
    Orchestrated multi-step tutoring flow using RAG + multiple LLM calls.
    """
    result = run_tutoring_pipeline(payload.question.strip())
    return TutoredResponse(**result)

@app.post("/ask_langchain", response_model=LangchainAnswerResponse)
async def ask_langchain(payload: QuestionRequest):
    """
    RAG question-answering using LangChain's RetrievalQA over the same knowledge base.
    """
    question = payload.question.strip()
    start = time.time()

    result = lc_qa_chain.invoke({"query": question})
    end = time.time()

    answer = result["result"]
    source_docs = result.get("source_documents", [])
    sources = list({doc.metadata.get("source", "unknown") for doc in source_docs})

    latency_ms = (end - start) * 1000.0

    return LangchainAnswerResponse(
        answer=answer,
        latency_ms=latency_ms,
        sources=sources,
    )


