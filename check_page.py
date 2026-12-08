# -*- coding: utf-8 -*-
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_collection("my_docs")

for p in [48, 49, 60, 61, 62, 63]:
    r = col.get(where={"page": p})
    print(f"=== 第 {p} 页：{len(r['documents'])} 块 ===")
    for d in r["documents"][:2]:
        print(d[:200].replace("\n", " "))
    print()