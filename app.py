from fastapi import FastAPI, File, UploadFile
from contextlib import asynccontextmanager
from PIL import Image
import io

from model import FraudModel

fraud_model = FraudModel()


# Setup code & cleanup code
@asynccontextmanager
async def lifespan(app: FastAPI):
    fraud_model.load()
    yield
    print("Shutting down server")


# Create web application object
app = FastAPI(title="ID Fraud Detection API",
              description="LayoutLMv3-based document fraud detection",
              version="1.0",
              lifespan=lifespan)


# Health check
@app.get("/")
def root():
    return {"status": "ok", "message": "ID Fraud API is running"}


# Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes))

    result = fraud_model.predict(image)

    return result
