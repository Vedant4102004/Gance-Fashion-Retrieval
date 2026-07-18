import torch
from PIL import Image
from transformers import BlipProcessor, BlipForImageTextRetrieval
from src.config import Config

class CrossEncoderReRanker:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = BlipProcessor.from_pretrained(Config.RERANK_MODEL_NAME)
        self.model = BlipForImageTextRetrieval.from_pretrained(
            Config.RERANK_MODEL_NAME
        ).to(self.device)

    def compute_rerank_score(self, text_query: str, image_path: str) -> float:
        """Calculates cross-attention alignment score between text and image."""
        image = Image.open(image_path).convert("RGB")
        
        inputs = self.processor(images=image, text=text_query, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs, use_itm_head=True)
            probs = torch.softmax(outputs.itm_score, dim=-1)
            score = probs[0][1].item()
            
        return score