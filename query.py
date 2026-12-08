# -*- coding: utf-8 -*-
"""
RAG 第 4 步：检索

用法：.\\venv\\Scripts\\python.exe query.py
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer
import chromadb

COLLECTION = "my_docs"

# bge 系列官方建议：查询时加这句指令前缀，检索效果更好
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name=COLLECTION)

print(f"库内共 {collection.count()} 条片段")
print("输入问题开始检索，输 q 退出")

while True:
    question = input("\n问点什么：").strip()
    if question.lower() == "q":
        break
    if not question:
        continue

    q_vec = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    result = collection.query(query_embeddings=q_vec, n_results=4)

    docs = result["documents"][0]
    metas = result["metadatas"][0]
    dists = result["distances"][0]

    for i, (doc, meta, dist) in enumerate(zip(docs, metas, dists)):
        sim = 1 - dist
        print(
            f"\n[{i + 1}] 相似度 {sim:.4f} | "
            f"{meta['source']} 第 {meta['page']} 页 第 {meta['chunk']} 段"
        )
        print(doc[:250].replace("\n", " "))
