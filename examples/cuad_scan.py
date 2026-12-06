"""Find illustrative CUAD cases with query-only LLM rationales.

Start llama-server with the official Qwen2.5-0.5B-Instruct Q4_K_M GGUF on
127.0.0.1:8976. Run this script with --cache pointing at the same pinned
CUAD/MiniLM assets as cuad_demo.py. It writes the generated rationales and
every scored case, so the showcased case is auditable. No gold labels,
contract excerpts, or filenames are sent to the model.
"""
import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from meteora_rag import MeteoraReranker

from cuad_demo import MiniLMEncoder

QUESTIONS = {
    "Anti-Assignment": "Is consent or notice required to assign the agreement to a third party?",
    "Change Of Control": "Does a change in ownership trigger consent, notice, or termination rights?",
    "Audit Rights": "Can either party inspect its counterparty for compliance?",
    "Post-Termination Services": "Must either party keep providing services after the agreement ends?",
    "Termination For Convenience": "Can a party end the agreement without alleging a breach?",
    "Source Code Escrow": "Must a supplier arrange for a third party to hold its source code?",
}
SYSTEM = (
    "Expand a contract search query into a comma-separated list of phrases that "
    "could appear verbatim in the relevant clause. Include synonyms and drafting "
    "formulations. Return only five short phrases, no explanation."
)


def generate(question, server):
    payload = {
        "model": "qwen2.5-0.5b-instruct-q4_k_m",
        "temperature": 0,
        "seed": 42,
        "max_tokens": 85,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Which law governs the agreement?"},
            {"role": "assistant", "content": "governed by, construed in accordance with, laws of the state, choice of law, conflict of laws"},
            {"role": "user", "content": "Do parties have to keep information confidential?"},
            {"role": "assistant", "content": "hold in strict confidence, unauthorized disclosure, receiving party, sole purpose, confidential information"},
            {"role": "user", "content": question},
        ],
    }
    req = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        answer = json.load(response)["choices"][0]["message"]["content"].strip()
    if not answer:
        raise ValueError("Empty model output")
    return answer


class CachedEncoder:
    def __init__(self, encoder):
        self.encoder = encoder
        self.cache = {}

    def encode(self, texts, **kwargs):
        key = tuple(texts)
        if key not in self.cache:
            self.cache[key] = np.vstack([
                self.encoder.encode(key[i:i + 16])
                for i in range(0, len(key), 16)
            ])
        return self.cache[key]


def scan(data, encoder, rationales):
    encoder = CachedEncoder(encoder)
    reranker = MeteoraReranker(encoder)
    result = []
    query_vectors = {cat: encoder.encode([q])[0] for cat, q in QUESTIONS.items()}
    for doc in data["data"]:
        for paragraph in doc["paragraphs"]:
            text = paragraph["context"]
            relevant = []
            words = list(re.finditer(r"\S+", text))
            bounds = [
                (words[i].start(), words[min(i + 100, len(words)) - 1].end())
                for i in range(0, len(words), 100)
            ]
            if len(bounds) < 10:
                continue
            for qa in paragraph["qas"]:
                category = qa["id"].rsplit("__", 1)[-1]
                if category not in QUESTIONS or len(qa["answers"]) != 1:
                    continue
                a = qa["answers"][0]
                n = len(a["text"].split())
                if not 8 <= n <= 60:
                    continue
                lo, hi = a["answer_start"], a["answer_start"] + len(a["text"])
                gold = [i for i, (l, r) in enumerate(bounds) if l <= lo and hi <= r]
                if len(gold) == 1 and text[lo:hi] == a["text"]:
                    relevant.append((qa, category, gold[0]))
            if not relevant:
                continue
            encoder.cache.clear()
            docs = [text[l:r] for l, r in bounds]
            embeddings = encoder.encode(docs)
            for qa, category, gold in relevant:
                scores = embeddings @ query_vectors[category]
                fixed = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
                trace = reranker.trace(
                    QUESTIONS[category], docs, rationales=[rationales[category]], verify=False
                )
                result.append({
                    "case_id": qa["id"], "category": category,
                    "candidate_count": len(docs), "gold_passage": gold + 1,
                    "fixed_rank_of_gold": fixed.index(gold) + 1,
                    "meteora_count": len(trace.indices), "meteora_hit": gold in trace.indices,
                })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8976")
    parser.add_argument("--rationale-file", type=Path, default=Path("cuad-rationales.json"))
    parser.add_argument("--out", type=Path, default=Path("cuad-scan.json"))
    args = parser.parse_args()
    if args.rationale_file.exists():
        rationales = json.loads(args.rationale_file.read_text())
    else:
        rationales = {cat: generate(question, args.server) for cat, question in QUESTIONS.items()}
        args.rationale_file.write_text(json.dumps(rationales, indent=2) + "\n")
    with zipfile.ZipFile(args.cache / "data.zip") as archive:
        with archive.open("test.json") as handle:
            data = json.load(handle)
    encoder = MiniLMEncoder(args.cache / "model.onnx", args.cache / "tokenizer.json")
    result = scan(data, encoder, rationales)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    winners = sorted(
        (r for r in result if r["meteora_hit"] and r["fixed_rank_of_gold"] > r["meteora_count"]),
        key=lambda r: (r["fixed_rank_of_gold"] / r["meteora_count"], r["fixed_rank_of_gold"]),
        reverse=True,
    )
    print(f"Scored {len(result)} cases. Strongest illustrative margins:")
    print(json.dumps(winners[:12], indent=2))


if __name__ == "__main__":
    main()
