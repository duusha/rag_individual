"""
Local chunking + cost estimation for the Medium RAG assignment.
No API calls — pure local prep. Run this BEFORE spending any money.

Usage:
    python3 chunk.py --csv medium-english-50mb.csv --chunk-size 512 --overlap 0.15
"""
import argparse, json, hashlib, sys
import pandas as pd
import tiktoken

# text-embedding-3-small uses the cl100k_base tokenizer
ENC = tiktoken.get_encoding("cl100k_base")

# OpenAI list price for text-embedding-3-small: $0.02 / 1M tokens
EMBED_PRICE_PER_1M = 0.02


def make_article_id(row, idx):
    """Stable id: prefer url hash, fall back to row index."""
    url = str(row.get("url", "")).strip()
    if url and url.lower() != "nan":
        return hashlib.md5(url.encode()).hexdigest()[:12]
    return f"row_{idx}"


def chunk_tokens(text, chunk_size, overlap_ratio):
    """Split a token list into overlapping windows."""
    tokens = ENC.encode(text)
    if not tokens:
        return []
    step = max(1, int(chunk_size * (1 - overlap_ratio)))
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start:start + chunk_size]
        if not window:
            break
        chunks.append(ENC.decode(window))
        if start + chunk_size >= len(tokens):
            break
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--overlap", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None, help="only process first N articles")
    ap.add_argument("--out", default="chunks.jsonl")
    args = ap.parse_args()

    if not (0 <= args.overlap <= 0.3):
        sys.exit("overlap must be between 0 and 0.3")
    if args.chunk_size > 1024:
        sys.exit("chunk_size must be <= 1024")

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    print(f"Loaded {len(df)} articles. Columns: {list(df.columns)}")

    records = []
    total_tokens = 0
    skipped = 0

    for idx, row in df.iterrows():
        text = str(row.get("text", "")).strip()
        if not text or text.lower() == "nan":
            skipped += 1
            continue
        aid = make_article_id(row, idx)
        chunks = chunk_tokens(text, args.chunk_size, args.overlap)
        for ci, ch in enumerate(chunks):
            tok = len(ENC.encode(ch))
            total_tokens += tok
            records.append({
                "id": f"{aid}_c{ci}",
                "article_id": aid,
                "chunk_index": ci,
                "title": str(row.get("title", "")),
                "authors": str(row.get("authors", "")),
                "tags": str(row.get("tags", "")),
                "url": str(row.get("url", "")),
                "chunk": ch,
                "n_tokens": tok,
            })

    with open(args.out, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cost = total_tokens / 1_000_000 * EMBED_PRICE_PER_1M
    n_articles = len({r["article_id"] for r in records})

    print("\n=== SUMMARY ===")
    print(f"Articles processed : {n_articles}  (skipped {skipped} empty)")
    print(f"Total chunks       : {len(records)}")
    print(f"Avg chunks/article : {len(records)/max(1,n_articles):.2f}")
    print(f"Total tokens       : {total_tokens:,}")
    print(f"chunk_size={args.chunk_size}  overlap={args.overlap}")
    print(f"Est. embedding cost: ${cost:.4f}")
    print(f"Output written to  : {args.out}")


if __name__ == "__main__":
    main()
