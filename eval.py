# -*- coding: utf-8 -*-
import os, json, csv, time
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import requests
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import chromadb

load_dotenv()
API_KEY = os.getenv("DEEPSEEK_API_KEY")
COLLECTION = "my_docs"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

print("加载模型...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
client = chromadb.PersistentClient(path="./chroma_db")

SYSTEM_PROMPT = """你是基于文档回答问题的助手，必须遵守：
1. 只依据「资料」部分回答，不要用你自己的知识补充
2. 每个结论后面标注来源页码，格式 [第X页]
3. 资料里没有答案就直说「文档中没有找到相关内容」，绝不编造
4. 回答具体，优先引用原文关键句
"""

def retrieve(question, k=4):
    col = client.get_collection(COLLECTION)
    qv = model.encode([QUERY_PREFIX + question], normalize_embeddings=True).tolist()
    r = col.query(query_embeddings=qv, n_results=k)
    return list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))


def ask(question, k=4):
    items = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[第{m['page']}页]\n{d}" for d, m, _ in items)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"资料：\n{context}\n\n问题：{question}"},
    ]
    r = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={"model": "deepseek-chat", "messages": messages,"temperature": 0},
        timeout=60,
    )
    if r.status_code != 200:
        raise Exception(f"HTTP {r.status_code}: {r.text[:150]}")
    return r.json()["choices"][0]["message"]["content"], items


with open("questions.json", encoding="utf-8") as f:
    questions = json.load(f)

print(f"库中片段数：{client.get_collection(COLLECTION).count()}")
print(f"共 {len(questions)} 题，开始评测\n" + "=" * 60)

rows = []
for item in questions:
    t0 = time.time()
    try:
        answer, items = ask(item["q"], k=4)
        err = ""
    except Exception as e:
        answer, items, err = "", [], str(e)[:120]
    cost = round(time.time() - t0, 2)

    hit_pages = [m["page"] for _, m, _ in items]
    top1_sim = round(1 - items[0][2], 3) if items else 0

    gold = item.get("gold_pages") or []
    recall_hit = any(p in hit_pages for p in gold) if gold else None

    refused = any(k in answer for k in ["没有找到", "未找到", "无法确定", "未提及", "没有提及"])

    # 纠正类检测：模型有没有指出题目里的前提是错的
    CORRECT_WORDS = ["实际", "并非", "不符", "应为", "不是", "错误", "有误", "正确", "应当", "而不是"]
    corrected = any(w in answer for w in CORRECT_WORDS)

    if item["type"].startswith("陷阱") and not item.get("expect_refuse", False):
        # 错误前提 / 跨条混淆：必须指出前提有误
        refuse_correct = corrected
        judge_note = "纠正" if corrected else "未纠正"
    else:
        refuse_correct = (refused == item.get("expect_refuse", False))
        judge_note = "拒答" if refused else "作答"

    mark_r = "—" if recall_hit is None else ("✓" if recall_hit else "✗")
    mark_j = "✓" if refuse_correct else "✗"
    print(f"[{item['id']:02d}] {item['type']:<10} 召回={mark_r} 判定={mark_j}({judge_note}) 相似度={top1_sim} {cost}s")
    if err:
        print(f"     报错：{err}")

    rows.append({
        "id": item["id"], "doc": item.get("doc", ""), "type": item["type"],
        "question": item["q"], "gold_pages": gold, "hit_pages": hit_pages,
        "recall_hit": recall_hit, "top1_sim": top1_sim,
        "expect_refuse": item.get("expect_refuse", False), "refused": refused,
        "refuse_correct": refuse_correct, "cost_sec": cost,
        "answer": answer.replace("\n", " ")[:400], "err": err,
        "manual_correct": "",
    })

with open("eval_result_基线.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

print("=" * 60)
print(f"完成，结果已写入 eval_result.csv")