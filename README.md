# ID Fraud Detection API

**Live API Demo:**  
https://id-fraud-api-310110033138.us-central1.run.app/docs

**Hugging Face Interactive Demo:**  
https://huggingface.co/spaces/twktan/layoutlmv3-id-fraud-detector

---

## Overview
This project is a production-style machine learning (ML) API that detects fraudulent identity (ID) documents using a vision-language transformer (LayoutLMv3) finetuned on IDNet using Optuna.

It demonstrates end-to-end ML engineering:
- Model inference with PyTorch
- API serving with FastAPI
- Containerization with Docker
- Deployment on Google Cloud Run

Please note that this project focuses on demonstrating end-to-end ML system deployment rather than achieving state-of-the-art accuracy. Therefore, this finetuned model should be considered a prototype.

---

## Problem-to-solve

Manual verification of ID documentation is time-consuming and prone to human error.

---

## Solution

Built an ID document binary classification system that predicts whether an identity document is:
- ✅ Authentic  
- ⚠️ Fraudulent  

The model is exposed via a REST API for real-time inference.

---

## Usage

### Option 1: FastAPI Swagger UI
1. Go to:  
   https://id-fraud-api-310110033138.us-central1.run.app/docs  
2. Use `/predict`
3. Upload an image

---

### Option 2: Python script

```bash
python test_api.py
```

---
