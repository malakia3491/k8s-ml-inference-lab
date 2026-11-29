import lorem
from fastapi import FastAPI

MODEL_VERSION = "v1.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)

@app.get("/health")
def health() -> dict:
    raise RuntimeError("Сервис не работает!")
    return {"status": "ok"}


@app.get("/infer")
def infer() -> dict:
    raise RuntimeError("Модель сломана!")
    return {
        "model_version": MODEL_VERSION,
        "result": lorem.sentence(),
    }
