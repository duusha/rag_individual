#!/usr/bin/env python3
"""
Hyperparameter experiment on a SUBSET (cost-efficient).
Compares chunk_size x overlap configs by retrieval relevance on labelled questions.
Embeds each config into a temporary index, queries, scores, then reports.

.env required: LLModAi_API, Pineconce_API
"""
import os, json, hashlib, time, argparse
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from pinecone import Pinecone, ServerlessSpec
import tiktoken
import pandas as pd

load_dotenv()
ENC = tiktoken.get_encoding("cl100k_base")
BASE_URL = "https://api.llmod.ai/v1"
EMBED_MODEL = "4UHRUIN-text-embedding-3-small"
EMBED_DIM = 1536
KEY = os.getenv("LLModAi_API")
PC = Pinecone(api_key=os.getenv("Pineconce_API"))
EMB = OpenAIEmbeddings(api_key=KEY, base_url=BASE_URL, model=EMBED_MODEL)

# configs to compare: (chunk_size, overlap)
CONFIGS = [
    (256, 0.10),
    (512, 0.15),
    (1024, 0.20),
]

# labelled questions: which article_id SHOULD be retrieved (from the 200-chunk subset)
LABELLED = [
    ("Summarise how the coronavirus pandemic and isolation affect the brain.", "af559414a8a4"),
    ("How can smell training change your brain in six weeks?", "e06a8652d58c"),
    ("Marketing advice for an introvert who finds self-promotion draining.", "4f485dbe288e"),
    ("How can a popular blog series be turned into a bestselling book?", "697e15cf4ea3"),
    ("What does loss aversion mean for customer choice in marketing?", "f6e62aabda16"),
]

TOP_KS = [3, 5, 8]


def make_id(row, idx):
    url = str(row.get("url", "")).strip()
    return hashlib.md5(url.encode()).hexdigest()[:12] if url and url != "nan" else f"row_{idx}"


def chunk_tokens(text, size, overlap):
    toks = ENC.encode(text)
    if not toks:
        return []
    step = max(1, int(size * (1 - overlap)))
    out = []
    for s in range(0, len(toks), step):
        w = toks[s:s + size]
        if not w:
            break
        out.append(ENC.decode(w))
        if s + size >= len(toks):
            break
    return out


def build_subset(csv, n_articles):
    df = pd.read_csv(csv).head(n_articles)
    recs = []
    for idx, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if not text or text == "nan":
            continue
        recs.append((make_id(row, idx), str(row.get("title", "")), text))
    return recs


def ensure_index(name):
    if name not in [i["name"] for i in PC.list_indexes()]:
        PC.create_index(name=name, dimension=EMBED_DIM, metric="cosine",
                        spec=ServerlessSpec(cloud="aws", region="us-east-1"))
        while not PC.describe_index(name).status["ready"]:
            time.sleep(1)
    return PC.Index(name)


def embed_and_upload(recs, size, overlap, index):
    payload = []
    for aid, title, text in recs:
        for ci, ch in enumerate(chunk_tokens(text, size, overlap)):
            payload.append({"aid": aid, "title": title, "chunk": ch, "id": f"{aid}_c{ci}"})
    # batch embed
    for i in range(0, len(payload), 100):
        batch = payload[i:i+100]
        vecs = EMB.embed_documents([p["chunk"] for p in batch])
        index.upsert(vectors=[
            {"id": p["id"], "values": v,
             "metadata": {"article_id": p["aid"], "title": p["title"]}}
            for p, v in zip(batch, vecs)
        ])
    return len(payload)


def evaluate(index, top_k):
    """Return: hit_rate (fraction where target retrieved), mean top score, mean rank of target."""
    hits, top_scores, ranks = 0, [], []
    for q, target in LABELLED:
        qv = EMB.embed_query(q)
        res = index.query(vector=qv, top_k=top_k, include_metadata=True)
        ids = [m["metadata"]["article_id"] for m in res["matches"]]
        scores = [m["score"] for m in res["matches"]]
        top_scores.append(scores[0] if scores else 0)
        if target in ids:
            hits += 1
            ranks.append(ids.index(target) + 1)
    return {
        "hit_rate": hits / len(LABELLED),
        "mean_top_score": sum(top_scores) / len(top_scores),
        "mean_rank_when_hit": (sum(ranks) / len(ranks)) if ranks else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--articles", type=int, default=200)
    args = ap.parse_args()

    recs = build_subset(args.csv, args.articles)
    print(f"Subset: {len(recs)} articles\n")

    results = []
    for size, overlap in CONFIGS:
        name = f"exp-{size}-{int(overlap*100)}"
        print(f"=== config chunk_size={size} overlap={overlap} (index {name}) ===")
        idx = ensure_index(name)
        n = embed_and_upload(recs, size, overlap, idx)
        time.sleep(3)  # let upserts settle
        print(f"  uploaded {n} chunks")
        for tk in TOP_KS:
            m = evaluate(idx, tk)
            row = {"chunk_size": size, "overlap": overlap, "top_k": tk, **m}
            results.append(row)
            print(f"  top_k={tk}: hit_rate={m['hit_rate']:.2f} "
                  f"mean_top_score={m['mean_top_score']:.3f} "
                  f"mean_rank={m['mean_rank_when_hit']}")
        print()

    with open("experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("=== BEST CONFIGS ===")
    best_hit = max(results, key=lambda r: (r["hit_rate"], -r["top_k"]))
    best_score = max(results, key=lambda r: r["mean_top_score"])
    print(f"Best hit_rate: cs={best_hit['chunk_size']} ov={best_hit['overlap']} "
          f"k={best_hit['top_k']} -> {best_hit['hit_rate']:.2f}")
    print(f"Best mean_top_score: cs={best_score['chunk_size']} ov={best_score['overlap']} "
          f"k={best_score['top_k']} -> {best_score['mean_top_score']:.3f}")
    print("\nResults saved to experiment_results.json")
    print("To clean up temporary indexes later:")
    for size, overlap in CONFIGS:
        print(f"  pc.delete_index('exp-{size}-{int(overlap*100)}')")


if __name__ == "__main__":
    main()
