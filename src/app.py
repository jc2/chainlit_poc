from fastapi import FastAPI
from pydantic import BaseModel

from src.agent import agent

app = FastAPI()

class ChatRequest(BaseModel):
    message: str

@app.get("/")
def read_root():
    return {"message": "Hello FastAPI"}

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    result = await agent.run(request.message)
    return {"reply": result.output}
