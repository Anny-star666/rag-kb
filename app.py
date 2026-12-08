# -*- coding: utf-8 -*-
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from collections import defaultdict
import streamlit as st
import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()
API_KEY = os.getenv("DEEPSEEK_API_KEY")
COLLECTION = "my_docs"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

st.set_page_config(page_title="文档问答", page_icon="📄", layout="wide")

@st.cache_resource
def load_model():
    return SentenceTransformer("BAAI/bge-small-zh-v1.5")

@st.cache_resource
def get_client():
    return chromadb.PersistentClient(path="./chroma_db")

model = load_model()
client = get_client()


def build_from_pdf(file_bytes, filename):
    with open("_upload.pdf", "wb") as f:
        f.write(file_bytes)
    reader = PdfReader("_upload.pdf")
    pages = [(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]
    if sum(len(t) for _, t in pages) < 500:
        return None, "这份 PDF 没有文字层（扫描件），需要先 OCR"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
    )
    chunks, metas = [], []
    counter = defaultdict(int)
    for page_no, text in pages:
        if not text.strip():
            continue
        for piece in splitter.split_text(text):
            if not piece.strip():
                continue
            chunks.append(piece)
            metas.append({"source": filename, "page": page_no, "chunk": counter[page_no]})
            counter[page_no] += 1

    embs = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)

    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(name=COLLECTION, metadata={"hnsw:space": "cosine"})
    for s in range(0, len(chunks), 100):
        e = min(s + 100, len(chunks))
        col.add(ids=[str(i) for i in range(s, e)], documents=chunks[s:e],
                embeddings=embs[s:e].tolist(), metadatas=metas[s:e])
    return col.count(), None


def ask(question, k=4):
    col = client.get_collection(COLLECTION)
    qv = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=qv, n_results=k)
    items = list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))
    context = "\n\n---\n\n".join(f"[第{m['page']}页]\n{d}" for d, m, _ in items)
    messages = [
        {"role": "system", "content": """你是基于文档回答问题的助手，必须遵守：
1. 只依据「资料」部分回答，不要用你自己的知识补充
2. 每个结论后面标注来源页码，格式 [第X页]
3. 资料里没有答案就直说「文档中没有找到相关内容」，绝不编造
4. 回答具体，优先引用原文关键句
5. 【前提核对】回答问题前，先核对问题中的前提（时间、数量、主体、适用范围）
   与资料是否一致。如果不一致，必须先明确指出「资料中实际为X，不是Y」，
   再依据资料回答正确内容。绝不顺着错误前提作答。"""},
        {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
    ]
    r = requests.post("https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": "deepseek-chat", "messages": messages}, timeout=60)
    if r.status_code != 200:
        raise Exception(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()["choices"][0]["message"]["content"], items


with st.sidebar:
    st.subheader("📚 知识库")
    uploaded = st.file_uploader("上传 PDF", type=["pdf"])
    if uploaded and st.button("建立知识库", use_container_width=True):
        with st.spinner("正在切分、向量化、入库..."):
            n, err = build_from_pdf(uploaded.getvalue(), uploaded.name)
        if err:
            try:
                old = client.get_collection(COLLECTION).count()
                st.error(f"❌ 建库失败：{err}")
                st.warning(f"⚠️ 当前库仍是旧的 {old} 条，未被替换")
            except Exception:
                st.error(f"❌ 建库失败：{err}")
        else:
            st.success(f"✅ 完成，共 {n} 条片段")

    if st.button("清空知识库", use_container_width=True):
        try:
            client.delete_collection(COLLECTION)
            st.success("已清空")
        except Exception:
            st.warning("当前没有知识库")

    st.divider()
    try:
        cnt = client.get_collection(COLLECTION).count()
        st.info(f"当前库：{cnt} 条片段")
        kb_ready = True
    except Exception:
        st.warning("还没有知识库")
        kb_ready = False

st.title("📄 文档问答")
st.caption("上传 PDF 建库，提问后答案带页码，引用可展开看原文")

if not kb_ready:
    st.info("👈 先在左侧上传一份 PDF，点「建立知识库」")
else:
    q = st.text_input("问点什么", placeholder="例如：审计整改的第一责任人是谁")
    if q:
        with st.spinner("检索并生成..."):
            try:
                answer, items = ask(q)
            except Exception as e:
                st.error(f"出错：{e}")
                answer, items = None, []
        if answer:
            st.markdown(answer)
            st.divider()
            st.caption("📎 参考片段（点击展开看原文）")
            for i, (doc, meta, dist) in enumerate(items):
                with st.expander(f"[{i+1}] 第 {meta['page']} 页 · 相似度 {1 - dist:.3f}"):
                    st.text(doc)