#!/usr/bin/env python3
"""
Embed chunks via llmod.ai (LangChain) and upsert into Pinecone.
Run once after chunk.py. Idempotent: re-running overwrites same ids.

.env required:
    LLModAi_API=...
    Pineconce_API=...

Usage:
    python3 upload.py --jsonl chunks.jsonl --index medium-rag --limit 200
    python3 upload.py --jsonl chunks.jsonl --index medium-rag
"""
import argparse, json, os, sys, time
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

BASE_URL = "https://api.llmod.ai/v1"
EMBED_MODEL = "4UHRUIN-text-embedding-3-small"
EMBED_DIM = 1536
EMBED_BATCH = 100
UPSERT_BATCH = 100
METADATA_CHAR_CAP = 8000

LLMOD_KEY = os.getenv("LLModAi_API")
PINECONE_KEY = os.getenv("Pineconce_API")


def load_records(path, limit):
    recs = [json.loads(line) for line in open(path)]
    return recs[:limit] if limit else recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="chunks.jsonl")
    ap.add_argument("--index", default="medium-rag")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not LLMOD_KEY:
        sys.exit("LLModAi_API not found in .env")
    if not PINECONE_KEY:
        sys.exit("Pineconce_API not found in .env")

    embeddings = OpenAIEmbeddings(api_key=LLMOD_KEY, base_url=BASE_URL, model=EMBED_MODEL)
    pc = Pinecone(api_key=PINECONE_KEY)

    existing = [i["name"] for i in pc.list_indexes()]
    if args.index not in existing:
        print(f"Creating index '{args.index}' (dim={EMBED_DIM}, cosine)...")
        pc.create_index(
            name=args.index,
            dimension=EMBED_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(args.index).status["ready"]:
            time.sleep(1)
    index = pc.Index(args.index)

    recs = load_records(args.jsonl, args.limit)
    print(f"Loaded {len(recs)} chunks. Embedding model: {EMBED_MODEL}")

    total, done, t0 = len(recs), 0, time.time()

    for i in range(0, total, EMBED_BATCH):
        batch = recs[i:i + EMBED_BATCH]
        texts = [r["chunk"] for r in batch]

        for attempt in range(5):
            try:
                vectors = embeddings.embed_documents(texts)
                break
            except Exception as e:
                wait = 2 ** attempt
                print(f"  embed error ({e}); retry in {wait}s")
                time.sleep(wait)
        else:
            sys.exit("Embedding failed after retries")

        to_upsert = []
        for r, vec in zip(batch, vectors):
            to_upsert.append({
                "id": r["id"],
                "values": vec,
                "metadata": {
                    "article_id": r["article_id"],
                    "title": r["title"][:1000],
                    "authors": r["authors"][:500],
                    "tags": r["tags"][:1000],
                    "url": r["url"][:500],
                    "chunk": r["chunk"][:METADATA_CHAR_CAP],
                },
            })

        for j in range(0, len(to_upsert), UPSERT_BATCH):
            index.upsert(vectors=to_upsert[j:j + UPSERT_BATCH])

        done += len(batch)
        print(f"  {done}/{total} embedded+upserted  ({done/(time.time()-t0):.0f}/s)")

    print("\n=== DONE ===")
    print(f"Index '{args.index}' vector count: {index.describe_index_stats().get('total_vector_count')}")
    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
