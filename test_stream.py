# -*- coding: utf-8 -*-
import json
import time

import requests

url = "http://127.0.0.1:8000/chat/stream"
payload = {"question": "审计整改的第一责任人是谁", "top_k": 4}

t0 = time.time()
t_retrieval = None
t_first_token = None

with requests.post(url, json=payload, stream=True) as r:
    print(f"状态码: {r.status_code}\n")

    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue

        data = line[6:]

        if data == "[DONE]":
            print("\n\n[DONE]")
            break

        obj = json.loads(data)

        if "sources" in obj:
            t_retrieval = time.time() - t0
            print(f"① 检索耗时: {t_retrieval:.2f}s")
            print(f"   引用: {obj['sources']}\n")

        elif "delta" in obj:
            if t_first_token is None:
                t_first_token = time.time() - t0
                print(f"② 首 token 延迟(含检索): {t_first_token:.2f}s")
                print(f"   纯模型首 token: {t_first_token - t_retrieval:.2f}s\n")
            print(obj["delta"], end="", flush=True)

total = time.time() - t0
print(f"\n\n③ 总耗时: {total:.2f}s")
print(f"   首字占比: {t_first_token / total * 100:.0f}%")