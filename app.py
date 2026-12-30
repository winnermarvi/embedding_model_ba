import os
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from fastembed import TextEmbedding

app = FastAPI()
model = TextEmbedding(
    "sentence-transformers/all-MiniLM-L6-v2",
    cache_dir="/tmp/model_cache",
)

class Texts(BaseModel):
    texts: list[str]

@app.post("/embed")
def embed(body: Texts, x_api_key: str = Header()):
    if x_api_key != os.environ["EMBED_API_KEY"]:
        raise HTTPException(401)
    return {"embeddings": [v.tolist() for v in model.embed(body.texts)]}