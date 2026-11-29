import lorem
from fastapi import FastAPI

MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/infer")
def infer(size: str) -> dict:
    result = ""
    if size == 'sentence':
        result = lorem.sentence()
    elif size == 'paragraph':
        result = lorem.paragraph()
    elif size == 'text':
        result = lorem.text()
    else:
        raise RuntimeError("Передан некорректный параметр!")
    
    return {
        "model_version": MODEL_VERSION,
        "result": result,
    }
