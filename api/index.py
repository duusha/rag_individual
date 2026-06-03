#!/usr/bin/env python3
"""
FastAPI app for the Medium RAG assistant.
Exposes:
    POST /api/prompt  -> answer a question using the RAG pipeline
    GET  /api/stats   -> report the active RAG hyperparameters

Deployed on Vercel. Secrets come from environment variables:
    LLModAi_API, Pineconce_API
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import rag_core as rag

app = FastAPI(title="Medium RAG Assistant")

# allow the grader / any client to call the API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PromptRequest(BaseModel):
    question: str


@app.get("/")
def root():
    return {"status": "ok", "service": "Medium RAG Assistant"}


@app.post("/api/prompt")
def prompt(req: PromptRequest):
    # heuristic: list-style questions benefit from article de-duplication
    q = req.question.lower()
    dedupe = any(w in q for w in ["list", "articles", "recommend several", "multiple"])
    return rag.answer(req.question, dedupe_by_article=dedupe)


@app.get("/api/stats")
def stats():
    return {
        "chunk_size": rag.CHUNK_SIZE,
        "overlap_ratio": rag.OVERLAP_RATIO,
        "top_k": rag.TOP_K,
    }
