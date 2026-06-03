#!/usr/bin/env python3
"""
Core RAG logic for the Medium assignment. Importable by the API layer.
Locally reads keys from .env; on Vercel they come from environment variables.
    LLModAi_API=...
    Pineconce_API=...

Clients are initialised lazily (on first use) so that importing this module
never performs network I/O - important for serverless cold starts.
"""
import os
from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

load_dotenv()

BASE_URL = "https://api.llmod.ai/v1"
EMBED_MODEL = "4UHRUIN-text-embedding-3-small"
CHAT_MODEL = "4UHRUIN-gpt-5-mini"
INDEX_NAME = "medium-rag"

# ---- hyperparameters (mirror these in /api/stats) ----
CHUNK_SIZE = 512
OVERLAP_RATIO = 0.15
TOP_K = 8
# ------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a Medium-article assistant that answers questions strictly and only "
    "based on the Medium articles dataset context provided to you (metadata and "
    "article passages). You must not use any external knowledge, the open internet, "
    "or information that is not explicitly contained in the retrieved context. "
    "If the answer cannot be determined from the provided context, respond: "
    "\"I don't know based on the provided Medium articles data.\" "
    "Always explain your answer using the given context, quoting or paraphrasing "
    "the relevant article passage or metadata when helpful. "
    "Be concise. When asked for titles only, return only titles."
)

_client = None
_index = None


def _get_client():
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("LLModAi_API"), base_url=BASE_URL)
    return _client


def _get_index():
    global _index
    if _index is None:
        pc = Pinecone(api_key=os.getenv("Pineconce_API"))
        _index = pc.Index(INDEX_NAME)
    return _index


def embed_query(text):
    resp = _get_client().embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def retrieve(question, top_k=TOP_K, dedupe_by_article=False):
    """Query Pinecone. Optionally keep only the best chunk per article_id."""
    qvec = embed_query(question)
    fetch_k = top_k * 4 if dedupe_by_article else top_k
    res = _get_index().query(vector=qvec, top_k=fetch_k, include_metadata=True)
    matches = res.get("matches", [])
    if dedupe_by_article:
        seen, deduped = set(), []
        for m in matches:
            aid = m["metadata"].get("article_id")
            if aid in seen:
                continue
            seen.add(aid)
            deduped.append(m)
            if len(deduped) >= top_k:
                break
        matches = deduped
    else:
        matches = matches[:top_k]
    context = []
    for m in matches:
        md = m["metadata"]
        context.append({
            "article_id": md.get("article_id"),
            "title": md.get("title"),
            "chunk": md.get("chunk"),
            "score": round(float(m["score"]), 4),
        })
    return context


def build_user_prompt(question, context):
    blocks = []
    for i, c in enumerate(context, 1):
        blocks.append(
            f"[{i}] Title: {c['title']}\n"
            f"Article ID: {c['article_id']}\n"
            f"Passage: {c['chunk']}"
        )
    ctx = "\n\n".join(blocks) if blocks else "(no context retrieved)"
    return (
        f"Context from Medium articles:\n\n{ctx}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the context above."
    )


def answer(question, top_k=TOP_K, dedupe_by_article=False):
    context = retrieve(question, top_k=top_k, dedupe_by_article=dedupe_by_article)
    user_prompt = build_user_prompt(question, context)
    resp = _get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    final = resp.choices[0].message.content
    return {
        "response": final,
        "context": context,
        "Augmented_prompt": {
            "System": SYSTEM_PROMPT,
            "User": user_prompt,
        },
    }


if __name__ == "__main__":
    import json, sys
    q = sys.argv[1] if len(sys.argv) > 1 else "What is this article about?"
    dedupe = "--dedupe" in sys.argv
    out = answer(q, dedupe_by_article=dedupe)
    print(json.dumps(out, ensure_ascii=False, indent=2))
