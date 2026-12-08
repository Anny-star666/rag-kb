# -*- coding: utf-8 -*-
import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

import rag_core


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动时加载一次，不要放在请求处理函数里
    rag_core.get_model()
    rag_core.get_client()
    print("模型和向量库已就绪")
    yield


app = FastAPI(title="RAG 知识库问答 API", version="1.0", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str
    top_k: int = 4


class Source(BaseModel):
    page: int
    score: float
    text: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    latency: float


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """非流式：一次性返回完整答案"""
    t0 = time.time()
    answer, items = rag_core.ask(req.question, req.top_k)
    return ChatResponse(
        answer=answer,
        sources=[
            Source(page=m["page"], score=round(1 - d, 3), text=doc[:200])
            for doc, m, d in items
        ],
        latency=round(time.time() - t0, 2),
    )


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """流式：SSE 逐块返回"""

    def gen():
        t0 = time.time()
        items = rag_core.retrieve(req.question, req.top_k)

        # 先把引用发出去
        src = [
            {"page": m["page"], "score": round(1 - d, 3)}
            for _, m, d in items
        ]
        yield f"data: {json.dumps({'sources': src}, ensure_ascii=False)}\n\n"

        # 再逐块发答案
        first = True
        for piece in rag_core.ask_stream(req.question, req.top_k, items=items):
            if first:
                print(f"首字延迟: {time.time() - t0:.2f}s")
                first = False
            yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"

        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")