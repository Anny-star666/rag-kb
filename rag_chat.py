# -*- coding: utf-8 -*-
"""
RAG 第 5 步：检索 + 生成 + 引用
用法: python rag_chat.py
"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
URL = "https://api.deepseek.com/chat/completions"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

print("加载模型...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="my_docs")
print(f"知识库就绪，共 {collection.count()} 条片段\n")

SYSTEM_PROMPT = """你是基于文档回答问题的助手，必须遵守：
1. 只依据「资料」部分回答，不要用你自己的知识补充
2. 每个结论后面标注来源页码，格式 [第X页]
3. 资料里没有答案就直说「文档中没有找到相关内容」，绝不编造
4. 回答具体，优先引用原文关键句"""


def retrieve(question, k=4):
    """检索：把问题向量化，在库里找最接近的 k 条"""
    q_vec = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    r = collection.query(query_embeddings=q_vec, n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))


def ask(question, k=4):
    """生成：检索结果拼进 prompt，交给 DeepSeek"""
    items = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[第{m['page']}页]\n{d}" for d, m, _ in items)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
    ]

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": "deepseek-chat", "messages": messages, "stream": False}

    resp = requests.post(URL, headers=headers, json=payload, timeout=60)
    if resp.status_code != 200:
        raise Exception(f"HTTP {resp.status_code}: {resp.text[:200]}")
    return resp.json()["choices"][0]["message"]["content"], items


if __name__ == "__main__":
    while True:
        q = input("\n问点什么（q 退出）：").strip()
        if q.lower() == "q":
            break
        if not q:
            continue
        try:
            answer, items = ask(q)
            print("\n" + "=" * 60)
            print(answer)
            print("-" * 60)
            print("召回的 4 条：")
            for i, (doc, meta, dist) in enumerate(items):
                print(f"  [{i+1}] 第{meta['page']}页 相似度{1-dist:.3f}  {doc[:40]}...")
        except Exception as e:
            print(f"出错：{e}")
