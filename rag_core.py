# -*- coding: utf-8 -*-
"""
RAG 核心逻辑：检索 + 生成
被 app.py（Streamlit）、api.py（FastAPI）、eval.py（评测）共用
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import json
import requests
import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
COLLECTION = "my_docs"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
LLM_URL = "https://api.deepseek.com/chat/completions"

SYSTEM_PROMPT = """你是基于文档回答问题的助手，必须遵守：
1. 只依据「资料」部分回答，不要用你自己的知识补充
2. 每个结论后面标注来源页码，格式 [第X页]
3. 资料里没有答案就直说「文档中没有找到相关内容」，绝不编造
4. 回答具体，优先引用原文关键句
5. 【前提核对】回答问题前，先核对问题中的前提（时间、数量、主体、适用范围）
   与资料是否一致。如果不一致，必须先明确指出「资料中实际为X，不是Y」，
   再依据资料回答正确内容。绝不顺着错误前提作答。"""


# ---------- 单例：模型和向量库只加载一次 ----------
_model = None
_client = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
    return _model


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path="./chroma_db")
    return _client


# ---------- 检索 ----------
def retrieve(question, k=4):
    """
    检索相关片段。
    返回 [(文档文本, metadata字典, 距离), ...]
    注意：距离是 cosine distance，相似度 = 1 - 距离
    """
    col = get_client().get_collection(COLLECTION)
    qv = get_model().encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=qv, n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))


# ---------- 拼 prompt ----------
def build_messages(question, items):
    context = "\n\n---\n\n".join(
        f"[第{m['page']}页]\n{d}" for d, m, _ in items
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
    ]


# ---------- 非流式问答 ----------
def ask(question, k=4):
    """
    返回 (答案文本, items)
    """
    items = retrieve(question, k)
    messages = build_messages(question, items)

    r = requests.post(
        LLM_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0,          # 关键：消除随机性
        },
        timeout=60,
    )
    if r.status_code != 200:
        raise Exception(f"HTTP {r.status_code}: {r.text[:200]}")

    return r.json()["choices"][0]["message"]["content"], items


# ---------- 流式问答 ----------
def ask_stream(question, k=4, items=None):
    """
    逐块 yield 答案文本。
    items 可以外部传入（避免重复检索），不传则内部检索。
    """
    if items is None:
        items = retrieve(question, k)
    messages = build_messages(question, items)

    resp = requests.post(
        LLM_URL,
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": 0,
            "stream": True,
        },
        stream=True,
        timeout=120,
    )
    if resp.status_code != 200:
        raise Exception(f"HTTP {resp.status_code}: {resp.text[:200]}")

    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        payload = line[6:].strip()
        if payload == "[DONE]":
            break
        try:
            delta = json.loads(payload)["choices"][0]["delta"].get("content")
        except (KeyError, IndexError, json.JSONDecodeError):
            continue
        if delta:
            yield delta