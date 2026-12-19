"""Construct the same candidate set for all four text methods."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from corpus import CACHE, corpus
from get_model import MODEL_DIR, WEIGHTS, check

ANCHORS = {
    "主题": [
        "公司主营人形机器人及具身智能机器人本体和核心零部件。",
        "企业自主开发灵巧手、机器人关节模组、触觉传感器及驱动器。",
        "公司研发具身智能大模型、机器人感知决策、运动控制和操作系统。",
        "人形机器人在工业制造、物流、家庭服务等真实场景部署应用。",
    ],
    "背景": [
        "全球人形机器人出货量预测及未来市场规模和行业发展趋势。",
        "政策支持具身智能产业发展，行业加快迈向规模化生产。",
        "上市公司主营传统业务，未涉及具身智能机器人相关产品。",
    ],
    "研发": [
        "公司正在布局人形机器人相关技术，项目仍在研发阶段。",
        "企业自主研发具身智能模型并完成原型机设计、关节样机开发。",
        "公司计划将产品拓展至具身智能机器人领域，目前尚未供货。",
    ],
    "验证": [
        "公司已将人形机器人零部件样品送给客户验证，正在进行适配测试。",
        "公司具身智能机器人已进入客户小批量验证并取得项目定点。",
        "公司研发的灵巧手和关节模组通过客户测试，进入试用阶段。",
    ],
    "交付": [
        "公司人形机器人业务已获得批量订单并实现规模化销售收入。",
        "公司向客户批量交付人形机器人关节和核心零部件。",
        "报告期内公司具身智能机器人产品已经小批量生产并供货。",
    ],
}
TEXTS = sum(ANCHORS.values(), [])


def grouped(scores):
    start = 0
    result = []
    for names in ANCHORS.values():
        end = start + len(names)
        result.append(scores[:, start:end].max(axis=1))
        start = end
    return np.stack(result, axis=1)


def lexical_vectorizer():
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 3),
        min_df=3,
        max_features=85000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )


def lexical_retrieval(docs):
    tfidf = lexical_vectorizer()
    tfidf.fit(d["text"] for d in docs if d["split"] != "测试")
    anchors = tfidf.transform(TEXTS)
    blocks = []
    for i in range(0, len(docs), 3000):
        block = tfidf.transform(d["text"] for d in docs[i : i + 3000])
        blocks.append(grouped((block @ anchors.T).toarray()))
    return np.vstack(blocks)


BUSINESS = "本公司围绕具身智能或人形机器人开展本体、核心零部件、感知控制或软件系统的研发和应用。"


def semantic_retrieval(docs, digest):
    texts = [BUSINESS] + TEXTS + [d["text"] for d in docs]
    n = 1 + len(TEXTS)
    for name, (_, expected) in WEIGHTS.items():
        if not check(MODEL_DIR / name, expected):
            raise ValueError("Run python get_model.py first")
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    def embed(batch_text):
        batch = tok.encode_batch(batch_text)
        if len(batch[0].ids) > 256:
            raise ValueError("Chunk too long, resegment before embedding")
        inputs = {
            name: np.asarray([getattr(row, attribute) for row in batch], dtype=np.int64)
            for name, attribute in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        vec = sess.run(["last_hidden_state"], inputs)[0][:, 0, :]
        return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)

    queries = embed(texts[:n])
    order = sorted(range(len(docs)), key=lambda i: len(texts[n + i]))
    result = np.empty((len(docs), n), dtype=np.float32)
    checkpoint = CACHE / "blocks" / digest
    checkpoint.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(order), 2048):
        file = checkpoint / f"{start}.npy"
        indexes = order[start : start + 2048]
        if not file.exists():
            batches = []
            for i in range(0, len(indexes), 32):
                x = embed([texts[n + j] for j in indexes[i : i + 32]])
                batches.append(x @ queries.T)
            tmp = file.with_suffix(".tmp.npy")
            np.save(tmp, np.vstack(batches))
            tmp.replace(file)
        result[indexes] = np.load(file, allow_pickle=False)
        if start % 8192 == 0:
            print("BGE", start + len(indexes), "/", len(docs), flush=True)
    return result


def run(data):
    CACHE.mkdir(exist_ok=True)
    docs = corpus(data)
    print("Valid passages:", len(docs), flush=True)
    payload = json.dumps(docs, ensure_ascii=False)
    (CACHE / "passages.json").write_text(payload, encoding="utf8")
    digest = hashlib.sha256((payload + BUSINESS + str(ANCHORS) + str(WEIGHTS)).encode()).hexdigest()
    del payload
    raw = semantic_retrieval(docs, digest)
    np.savez_compressed(CACHE / "semantic.npz", digest=digest, raw=raw)
    print("Scoring TF-IDF", flush=True)
    tfidf = lexical_retrieval(docs)
    np.savez_compressed(
        CACHE / "full_scores.npz",
        digest=digest,
        bge=grouped(raw[:, 1:]),
        tfidf=tfidf,
        business=raw[:, 0],
        total=len(docs),
    )
    print("Done", raw.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    run(parser.parse_args().data)
