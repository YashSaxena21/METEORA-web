"""Reproduce the METEORA project site's one-contract CUAD walkthrough.

Python 3.11+; tested on Python 3.12 and x86-64 Linux with AVX2.
pip install meteora-rag==0.1.0 numpy==2.3.5 onnxruntime==1.32.0 tokenizers==0.23.3
python examples/cuad_demo.py > cuad-result.json

First run downloads about 41 MB of public data/model files to .cuad-demo-cache.
The CLI replays the recorded Qwen rationale; see cuad_scan.py to regenerate it.
Source: The Atticus Project, CUAD v1 test split (CC BY 4.0).
https://github.com/The-Atticus-Project/cuad
Paper: https://arxiv.org/abs/2103.06268
"""

import argparse
import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from meteora_rag import MeteoraReranker
from tokenizers import Tokenizer

DATA_REV = "67faa0e6023b04fcaae6cc09497ab00e5d63a2a2"
MODEL_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
CASE_ID = "OMINTO,INC_03_29_2004-EX-10-RESELLER AGREEMENT__Audit Rights"
QUERY = "Can either party inspect its counterparty for compliance?"
RATIONALE = "inspect for compliance, access to counterparty, access to counterparty's records, access to counterparty's systems, access to counterparty's records"
WORDS_PER_PASSAGE = 100


def checked_download(path, url, digest):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = urllib.request.urlopen(url, timeout=90)
        with payload:
            temporary = path.with_suffix(path.suffix + ".part")
            with temporary.open("wb") as out:
                while block := payload.read(1024 * 1024):
                    out.write(block)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
            temporary.unlink()
            raise ValueError(f"SHA-256 mismatch while downloading {path.name}")
        temporary.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for cached file {path}")
    return path


class MiniLMEncoder:
    """Pinned quantized MiniLM; attention-mask mean pooling and L2 normalization."""

    def __init__(self, model_path, tokenizer_path):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.inputs = {item.name for item in self.session.get_inputs()}

    def encode(self, texts, **_):
        tokens = self.tokenizer.encode_batch(list(texts))
        mask = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.asarray([token.type_ids for token in tokens], dtype=np.int64),
        }
        hidden = self.session.run(None, {key: inputs[key] for key in self.inputs})[0]
        vectors = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def load_case(data_path):
    with zipfile.ZipFile(data_path) as archive:
        with archive.open("test.json") as handle:
            dataset = json.load(handle)
    matches = [
        (paragraph["context"], qa)
        for doc in dataset["data"]
        for paragraph in doc["paragraphs"]
        for qa in paragraph["qas"]
        if qa["id"] == CASE_ID
    ]
    if len(matches) != 1:
        raise ValueError("Expected one matching CUAD test question")
    return matches[0]


def evaluate(text, qa, encoder):
    words = list(re.finditer(r"\S+", text))
    bounds = [
        (words[i].start(), words[min(i + WORDS_PER_PASSAGE, len(words)) - 1].end())
        for i in range(0, len(words), WORDS_PER_PASSAGE)
    ]
    docs = [text[start:end] for start, end in bounds]
    if len(qa["answers"]) != 1:
        raise ValueError("Expected one annotated answer span")
    answer = qa["answers"][0]
    start = answer["answer_start"]
    end = start + len(answer["text"])
    if text[start:end] != answer["text"]:
        raise ValueError("Annotated text doesn't match the contract offsets")
    gold = [i for i, (left, right) in enumerate(bounds) if left <= start and end <= right]
    if len(gold) != 1:
        raise ValueError("This walkthrough expects the annotated clause inside one passage")
    scores = encoder.encode(docs) @ encoder.encode([QUERY])[0]
    fixed = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
    trace = MeteoraReranker(encoder).trace(QUERY, docs, rationales=[RATIONALE], verify=False)
    if not trace.indices:
        raise ValueError("Expected a nonempty METEORA selection")
    return {
        "case_id": CASE_ID,
        "dataset_revision": DATA_REV,
        "model_revision": MODEL_REV,
        "rationale_model": "Qwen2.5-0.5B-Instruct (Q4_K_M GGUF)",
        "rationale_model_revision": "9217f5db79a29953eb74d5343926648285ec7e67",
        "rationale_server_build": "llama.cpp b13034",
        "query": QUERY,
        "rationale": RATIONALE,
        "words_per_passage": WORDS_PER_PASSAGE,
        "candidate_count": len(docs),
        "gold_span": {
            "start": start,
            "end": end,
            "text": " ".join(answer["text"].split()),
            "passage": gold[0] + 1,
        },
        "fixed_rank_of_gold": fixed.index(gold[0]) + 1,
        "fixed_order": [i + 1 for i in fixed],
        "meteora_order": [i + 1 for i in trace.indices],
        "word_counts": {i + 1: len(doc.split()) for i, doc in enumerate(docs)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cuad-demo-cache"))
    args = parser.parse_args()
    data = checked_download(
        args.cache / "data.zip",
        f"https://raw.githubusercontent.com/The-Atticus-Project/cuad/{DATA_REV}/data.zip",
        "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a",
    )
    source = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}"
    model = checked_download(
        args.cache / "model.onnx",
        f"{source}/onnx/model_quint8_avx2.onnx",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    )
    tokenizer = checked_download(
        args.cache / "tokenizer.json",
        f"{source}/tokenizer.json",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    )
    from cuad_scan import CachedEncoder

    text, qa = load_case(data)
    encoder = CachedEncoder(MiniLMEncoder(model, tokenizer))
    print(json.dumps(evaluate(text, qa, encoder), indent=2))


if __name__ == "__main__":
    main()
