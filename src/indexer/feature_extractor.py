import torch
from PIL import Image
from fashion_clip.fashion_clip import FashionCLIP
from src.config import Config

class FeatureExtractor:
    def __init__(self):
        # Initializes Fashion-CLIP
        self.fclip = FashionCLIP(Config.DENSE_MODEL_NAME)
        
    def extract_image_embedding(self, image_path: str):
        """Extracts dense vector from a single raw image."""
        image = Image.open(image_path).convert("RGB")
        embeddings = self.fclip.encode_images([image], batch_size=1)
        return embeddings[0].tolist()

    def extract_text_embedding(self, text_query: str):
        """Extracts dense vector from text query."""
        embeddings = self.fclip.encode_text([text_query], batch_size=1)
        return embeddings[0].tolist()