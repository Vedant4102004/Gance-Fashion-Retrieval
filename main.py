import os
import sys
from src.indexer.feature_extractor import FeatureExtractor
from src.indexer.vector_store import VectorStoreManager
from src.retriever.search import HybridFashionRetriever
from src.config import Config

def run_indexer():
    print("Initializing Image Indexer Pipeline...")
    extractor = FeatureExtractor()
    db_manager = VectorStoreManager()
    
    if not os.path.exists(Config.DATA_DIR) or len(os.listdir(Config.DATA_DIR)) == 0:
        print(f"Error: Drop your images inside '{Config.DATA_DIR}' before running the indexer!")
        sys.exit(1)
        
    for filename in os.listdir(Config.DATA_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(Config.DATA_DIR, filename)
            print(f"Indexing: {filename}")
            
            img_emb = extractor.extract_image_embedding(img_path)
            db_manager.index_image(image_id=filename, embedding=img_emb, image_path=img_path)
            
    print("Database Indexing Completed successfully!")

def run_evaluation_queries():
    print("\nStarting Multimodal Evaluation Queries...")
    retriever = HybridFashionRetriever()
    
    eval_queries = [
        "A person in a bright yellow waterproof raincoat outerwear.",
        "Professional business attire inside a modern office.",
        "Someone wearing a blue shirt sitting on a park bench.",
        "Casual weekend outfit for a city walk.",
        "A close up of a red tie worn with a white shirt in a formal setting."
    ]
    
    for query in eval_queries:
        print(f"\n[Query]: '{query}'")
        matches = retriever.search(query, k=3)
        for rank, match in enumerate(matches, 1):
            print(f"  Rank {rank}: {match['image_path']} (Hybrid Score: {match['score']:.4f})")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--index":
        run_indexer()
    else:
        run_evaluation_queries()