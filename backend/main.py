import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from model import engine

ORIGINS = os.getenv("YEROX_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500")

app = FastAPI(title="Yerox AI API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS.split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=40)


@app.get("/api/health")
def health():
    return {"model": engine.MODEL_NAME, "ready": engine.is_ready()}


@app.post("/api/chat")
def chat(request: ChatRequest):
    try:
        reply = engine.generate([m.model_dump() for m in request.messages])
    except engine.ModelNotReady as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {"reply": reply}
