# -*- coding: utf-8 -*-
"""
RAG 第 2-3 步：文档切分 + 向量化 + 写入 Chroma

用法：
  1. 把 PDF 放到本目录，改名为 sample.pdf
  2. .\\venv\\Scripts\\python.exe build_index.py
"""
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import sys
from collections import defaultdict

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

PDF_PATH = "sample.pdf"
COLLECTION = "my_docs"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 150

# ========== 1. 读 PDF ==========
if not os.path.exists(PDF_PATH):
    print(f"[错误] 找不到 {PDF_PATH}")
    print(f"请把 PDF 放到这个目录并改名为 sample.pdf：{os.getcwd()}")
    sys.exit(1)

reader = PdfReader(PDF_PATH)
print(f"页数: {len(reader.pages)}")

pages = []
for i, page in enumerate(reader.pages):
    text = page.extract_text() or ""
    pages.append((i + 1, text))

total_chars = sum(len(t) for _, t in pages)
print(f"总字符数: {total_chars}")

if total_chars < 500:
    print("[错误] 提取到的文字极少，这份 PDF 很可能是扫描版（图片型），需要先 OCR")
    sys.exit(1)
print()

# ========== 2. 切分参数对比 ==========
print("=" * 62)
print("切分参数对比")
print("=" * 62)

COMBOS = [(300, 0), (500, 80), (700, 150), (1000, 0)]
results = {}

for size, overlap in COMBOS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks = []
    metas = []
    for page_no, text in pages:
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            if not piece.strip():
                continue
            chunks.append(piece)
            metas.append({"source": PDF_PATH, "page": page_no})
    lens = [len(c) for c in chunks]
    results[(size, overlap)] = (chunks, metas)
    print(
        f"size={size:4d} overlap={overlap:3d} -> {len(chunks):3d} 块   "
        f"平均 {sum(lens) // len(lens):4d} 字   最短 {min(lens):4d}   最长 {max(lens):4d}"
    )

print()
print("=" * 62)
print("抽查 A：1000/0 的第 5 块 —— 看是否混了多个话题")
print("=" * 62)
big = results[(1000, 0)][0]
if len(big) > 5:
    print(big[4][:400])

print()
print("=" * 62)
print("抽查 B：300/0 的第 5 块 —— 看是否被拦腰截断")
print("=" * 62)
small = results[(300, 0)][0]
if len(small) > 5:
    print(small[4][:400])
print()

# 正式切分：逐页独立，不跨页
CHUNK_SIZE = 700
CHUNK_OVERLAP = 150
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
)

chunks, metas = [], []
for page_no, text in pages:
    if not text.strip():
        continue
    for i, piece in enumerate(splitter.split_text(text)):
        if not piece.strip():
            continue
        chunks.append(piece)
        metas.append({"page": page_no, "chunk": i})

print("=" * 62)
print(f"正式建库：size={CHUNK_SIZE} overlap={CHUNK_OVERLAP}，共 {len(chunks)} 块")
print("=" * 62)

# ========== 4. 向量化 ==========
print("加载模型...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
print("开始向量化...")
embeddings = model.encode(chunks, show_progress_bar=True, normalize_embeddings=True)
print(f"向量形状: {embeddings.shape}")
print()

# ========== 5. 写入 Chroma ==========
client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection(COLLECTION)
    print("已删除旧的 collection（避免重复写入）")
except Exception:
    pass

collection = client.create_collection(
    name=COLLECTION,
    metadata={"hnsw:space": "cosine"},
)

BATCH = 100
for start in range(0, len(chunks), BATCH):
    end = min(start + BATCH, len(chunks))
    collection.add(
        ids=[str(i) for i in range(start, end)],
        documents=chunks[start:end],
        embeddings=embeddings[start:end].tolist(),
        metadatas=metas[start:end],
    )

print(f"写入完成，库内共 {collection.count()} 条")
print()
print("下一步：.\\venv\\Scripts\\python.exe query.py")
