import os
import chromadb
from src.config import Config

class VectorStoreManager:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=Config.DB_PATH)
        self.collection = self.client.get_or_create_collection(
            name="fashion_items", 
            metadata={"hnsw:space": "cosine"}
        )

    def index_image(self, image_id: str, embedding: list, image_path: str, attributes: dict = None):
        """Stores image embeddings along with optional attribute metadata."""
        metadata = {"image_path": image_path}
        if attributes:
            metadata.update(attributes)
            
        self.collection.add(
            embeddings=[embedding],
            ids=[image_id],
            metadatas=[metadata],
            documents=[image_id]
        )