# Medium Article RAG Assistant

A Retrieval-Augmented Generation system that answers questions **only** from a
corpus of ~7,600 English-language Medium articles. It retrieves relevant passages
from a Pinecone vector index and uses them to ground answers from a chat model,
refusing to answer when the corpus does not contain the information.

## Live URL

`https://ragindividual.vercel.app` — exposes the API endpoints described below.

## How it works

```
question
   │
   ▼
embed query  ──►  Pinecone top-k search  ──►  (optional) de-dupe by article
(text-embedding-3-small, 1536d)                          │
                                                          ▼
                                          build augmented prompt (system + context)
                                                          │
                                                          ▼
                                              gpt-5-mini  ──►  grounded answer
```

The corpus is chunked and embedded **once** offline, then stored in Pinecone. At
query time the service only embeds the question, searches the index, and calls the
chat model with the retrieved context. No re-embedding happens at request time.

## Models

| Role       | Model                              | Notes                |
|------------|------------------------------------|----------------------|
| Embeddings | `4UHRUIN-text-embedding-3-small`   | 1536 dimensions      |
| Chat       | `4UHRUIN-gpt-5-mini`               | grounded generation  |

Both are accessed through the `https://api.llmod.ai/v1` proxy.

## API

### `POST /api/prompt`

Request:
```json
{ "question": "Your natural language question here" }
```

Response:
```json
{
  "response": "Final natural language answer from the model.",
  "context": [
    { "article_id": "1234", "title": "Sample title", "chunk": "retrieved chunk", "score": 0.1234 }
  ],
  "Augmented_prompt": {
    "System": "the system prompt used to query the chat model",
    "User": "the user prompt used to query the chat model"
  }
}
```

### `GET /api/stats`

Returns the active RAG configuration:
```json
{ "chunk_size": 512, "overlap_ratio": 0.15, "top_k": 8 }
```

## Query categories supported

1. **Precise fact retrieval** — locate one specific article and return requested fields.
2. **Multi-result topic listing** — return up to 3 *distinct* articles (de-duplicated by `article_id`).
3. **Key idea summary** — retrieve a relevant article and summarise its central argument.
4. **Recommendation with justification** — recommend one article and justify from retrieved text.

The chat model is constrained by a system prompt to answer strictly from the
retrieved context and to reply `"I don't know based on the provided Medium articles
data."` when the context does not contain the answer.

## Project structure

| File              | Purpose                                                        |
|-------------------|----------------------------------------------------------------|
| `chunk.py`        | Read CSV, token-chunk articles, write `chunks.jsonl`, estimate embedding cost. |
| `upload.py`       | Embed chunks and upsert them into Pinecone (run once).         |
| `rag.py`          | Core RAG logic: embed query → search → build prompt → chat. Imported by the API. |
| `experiment.py`   | Hyperparameter experiment on a subset (see below).             |
| `api/`            | FastAPI endpoints (`/api/prompt`, `/api/stats`) for Vercel.    |

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file (never committed):
```
LLModAi_API=your_llmod_key
Pineconce_API=your_pinecone_key
```

Build the index (one-time):
```bash
python3 chunk.py  --csv medium-english-50mb.csv --chunk-size 512 --overlap 0.15
python3 upload.py --jsonl chunks.jsonl --index medium-rag
```

Run a query locally:
```bash
python3 rag.py "Find an article about building habits that stick, and recommend it."
```

---

# Hyperparameter Experiment

## Goal

Choose chunk size, overlap, and top-k, and justify the choice with measured
retrieval quality rather than defaults. Following the assignment's cost guidance,
parameters were tuned on a **representative 200-article subset** before scaling the
winning configuration to the full corpus, to avoid re-embedding the whole dataset
while experimenting.

## Method

For each configuration the same 200 articles were re-chunked, embedded with
`4UHRUIN-text-embedding-3-small` into a temporary Pinecone index (cosine), then
queried with a fixed set of labelled questions whose correct target article is known
in advance. Three configurations were compared across three top-k values:

| chunk_size | overlap | top-k values |
|-----------:|--------:|--------------|
| 256        | 0.10    | 3, 5, 8      |
| 512        | 0.15    | 3, 5, 8      |
| 1024       | 0.20    | 3, 5, 8      |

The five labelled questions span the assignment's categories: a summary question
(Cat. 3), a precise-fact question (Cat. 1), an evidence-based recommendation (Cat. 4),
and two additional topic-retrieval questions.

### Metrics

- **hit_rate** — fraction of questions where the correct article appears in top-k.
- **mean_top_score** — average cosine similarity of the top-ranked chunk.
- **mean_rank** — average position of the correct article when retrieved (1 = best).

## Results

| chunk_size | overlap | top-k | hit_rate | mean_top_score | mean_rank | chunks (200 art.) |
|-----------:|--------:|------:|---------:|---------------:|----------:|------------------:|
| 256        | 0.10    | 3     | 1.00     | 0.689          | 1.0       | 1128              |
| 256        | 0.10    | 5     | 1.00     | 0.689          | 1.0       | 1128              |
| 256        | 0.10    | 8     | 1.00     | 0.689          | 1.0       | 1128              |
| 512        | 0.15    | 3     | 1.00     | 0.670          | 1.0       | 619               |
| 512        | 0.15    | 5     | 1.00     | 0.670          | 1.0       | 619               |
| 512        | 0.15    | 8     | 1.00     | 0.670          | 1.0       | 619               |
| 1024       | 0.20    | 3     | 1.00     | 0.650          | 1.0       | 352               |
| 1024       | 0.20    | 5     | 1.00     | 0.651          | 1.0       | 352               |
| 1024       | 0.20    | 8     | 1.00     | 0.651          | 1.0       | 352               |

## Analysis

**hit_rate and mean_rank are saturated.** Every configuration retrieves the correct
article at rank 1 for all five questions, so retrieval correctness does not separate
the configurations and top-k has no measurable effect on accuracy in this regime
(rank 1 is already reached at k=3).

**mean_top_score shows a clean monotonic trend with chunk size:** 0.689 (256) →
0.670 (512) → 0.650 (1024). Smaller chunks score higher because a shorter passage is
semantically denser, so its embedding aligns more tightly with a short query, whereas
a larger chunk dilutes the vector with surrounding tokens. The effect is real but
small — ~6% from 1024 to 256, only ~2% from 512 to 256.

**Smaller chunks cost more.** Chunk count scales inversely with chunk size: 256 →
1128 chunks per 200 articles (5.6/article), 512 → 619 (3.1/article), 1024 → 352
(1.8/article). Extrapolated to the full corpus, 256 would produce roughly 47k vectors
versus ~26.5k for 512 — nearly double the index size, embedding cost, and tokens
pushed into the model context at a given top-k. The assignment explicitly penalises
pushing unnecessary data into the context.

**Chunk size interacts with question type.** Categories 3 (summary) and 4
(recommendation) need a chunk to contain a complete idea. At 256 tokens (~190 words)
an argument is frequently cut mid-thought; at 512 (~380 words) a self-contained point
usually fits. The 2% top-score edge of 256 does not offset this risk.

## Chosen configuration

```
chunk_size    = 512
overlap_ratio = 0.15
top_k         = 8
```

**512 / 0.15** — mean_top_score (0.670) within ~2% of the best (0.689 at 256) while
using roughly half the chunks: near-best retrieval similarity at materially lower
cost and context size, with chunks large enough to preserve complete ideas for the
summary and recommendation categories. The 0.15 overlap avoids splitting key
sentences across boundaries without inflating chunk count.

**top_k = 8** — accuracy is already maximal at k=3 for single-article questions, so a
large k is not needed for correctness. k=8 is a safety margin: (1) Category 2 ("list
3 distinct articles") benefits from retrieving several candidates before
de-duplicating by `article_id`; (2) the full corpus is far denser than the 200-article
subset, so more competing chunks exist. The chat model has been observed to ignore
irrelevant context and refuse when no passage answers the question, so extra context
does not degrade answers.

## Refusal validation

The chosen 512 configuration was also tested on questions that should NOT be
answerable (current weather, a meta "who created you" question, and an article absent
from the subset). Top scores for these fell in the 0.16–0.43 range, well below the
0.63–0.70 band for genuinely relevant questions, and the model correctly returned
`"I don't know based on the provided Medium articles data."` in every case. The score
gap supports 512 as a configuration that separates signal from noise cleanly.

## Cost note

Each experiment configuration was embedded only on the 200-article subset, keeping
experiment spend negligible. The full corpus was embedded exactly once using the
chosen 512/0.15 configuration, avoiding repeated re-embedding while tuning.
