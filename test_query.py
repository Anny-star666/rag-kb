# -*- coding: utf-8 -*-
"""
检索验收：跑 3 个问题，每个召回 4 条，看相似度和来源页码
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
import chromadb

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="my_docs")

QUESTIONS = [
    "审计法修订的背景是什么",
    "经济责任审计包括哪些内容",
    "虚假整改怎么追责",
]

for q in QUESTIONS:
    print("=" * 64)
    print(f"问题：{q}")
    print("=" * 64)
    q_vec = model.encode([QUERY_PREFIX + q], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=q_vec, n_results=4)

    for i, (doc, meta, dist) in enumerate(
        zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
    ):
        sim = 1 - dist
        print(f"\n[{i + 1}] 相似度 {sim:.4f} | 第 {meta['page']} 页 第 {meta['chunk']} 段")
        print(doc[:200].replace("\n", " "))
    print()
