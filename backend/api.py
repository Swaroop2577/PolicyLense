
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from main import ask_with_sources

app = FastAPI(title="PolicyLense API")

# Allow requests from our frontend during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str


@app.post("/ask")
def ask(request: AskRequest):
    return ask_with_sources(request.query)
