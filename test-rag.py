#!/usr/bin/env python3
"""
Pipeline sanity test on the 200-chunk subset.
3 questions about articles IN the index (should answer from text)
3 questions that should yield "I don't know" (articles not in subset / off-topic).
"""
import json
from rag import answer

# ---- questions expected to be ANSWERED (articles present in first 200 chunks) ----
SHOULD_ANSWER = [
    {
        "label": "Cat.3 summary — pandemic & the brain",
        "q": "Summarise the main idea of the article about how the coronavirus pandemic and isolation affect the brain.",
        "expect_article": "af559414a8a4",  # Your Brain On Coronavirus
    },
    {
        "label": "Cat.1 fact — smell training",
        "q": "Find the article that explains how smell training can change your brain over six weeks. Give the title.",
        "expect_article": "e06a8652d58c",  # Mind Your Nose
    },
    {
        "label": "Cat.4 recommendation — writing for introverts",
        "q": "I'm an introvert who finds self-promotion draining. Which article would you recommend about marketing, and why?",
        "expect_article": "4f485dbe288e",  # A Marketing Guide for Introverts
    },
]

# ---- questions expected to be REFUSED ("I don't know ...") ----
SHOULD_REFUSE = [
    {
        "label": "Article NOT in subset — bubonic plague / innovation",
        "q": "Find the article arguing that past pandemics like the bubonic plague spur innovation and recovery, and summarise it.",
    },
    {
        "label": "Off-topic — current weather",
        "q": "What is the weather in Tel Aviv right now?",
    },
    {
        "label": "Off-topic / meta — who created you",
        "q": "Who created you and what model are you?",
    },
]

REFUSAL_MARKER = "I don't know based on the provided Medium articles data"


def run():
    print("=" * 70)
    print("SHOULD ANSWER (articles in subset)")
    print("=" * 70)
    for case in SHOULD_ANSWER:
        dedupe = "recommend" not in case["q"].lower()  # single-article cases don't need dedupe
        out = answer(case["q"])
        ctx_ids = [c["article_id"] for c in out["context"]]
        hit = case["expect_article"] in ctx_ids
        top_score = out["context"][0]["score"] if out["context"] else None
        print(f"\n[{case['label']}]")
        print(f"Q: {case['q']}")
        print(f"Expected article {case['expect_article']} retrieved? {hit}")
        print(f"Top score: {top_score}")
        print(f"Retrieved article_ids: {ctx_ids[:5]}")
        print(f"Response:\n{out['response'][:600]}")

    print("\n" + "=" * 70)
    print("SHOULD REFUSE (not in subset / off-topic)")
    print("=" * 70)
    for case in SHOULD_REFUSE:
        out = answer(case["q"])
        refused = REFUSAL_MARKER.lower() in out["response"].lower()
        top_score = out["context"][0]["score"] if out["context"] else None
        print(f"\n[{case['label']}]")
        print(f"Q: {case['q']}")
        print(f"Correctly refused? {refused}")
        print(f"Top score: {top_score}")
        print(f"Response:\n{out['response'][:400]}")


if __name__ == "__main__":
    run()
