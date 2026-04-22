import torch
from transformers import LayoutLMv3Processor, LayoutLMv3ForSequenceClassification

MODEL_PATH = "best_model.pt"
BASE_MODEL = "microsoft/layoutlmv3-base"


class FraudModel:

    def __init__(self):
        self.model = None
        self.processor = None

    def load(self):
        print("Loading processor")

        self.processor = LayoutLMv3Processor.from_pretrained(BASE_MODEL,
                                                             apply_ocr=True)

        print("Loading model")

        self.model = LayoutLMv3ForSequenceClassification.from_pretrained(
            BASE_MODEL, num_labels=2)

        state_dict = torch.load(MODEL_PATH, map_location="cpu")
        self.model.load_state_dict(state_dict)

        self.model.eval()

        print("Model loaded successfully")

    def predict(self, image):
        image = image.convert("RGB")

        encoding = self.processor(image,
                                  return_tensors="pt",
                                  truncation=True,
                                  padding=True)

        with torch.no_grad():
            outputs = self.model(**encoding)

        probs = torch.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()

        return {
            "label": "Fraudulent" if pred == 1 else "Authentic",
            "confidence": float(probs.max())
        }
