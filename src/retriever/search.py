import torch
import chromadb
from src.config import Config
from src.indexer.feature_extractor import FeatureExtractor
from src.retriever.reranker import CrossEncoderReRanker

class HybridFashionRetriever:
    def __init__(self):
        # Initializing ML modules
        self.extractor = FeatureExtractor()
        self.reranker = CrossEncoderReRanker()
        
        self.chroma_client = chromadb.PersistentClient(path=Config.DB_PATH)
        
        try:
            self.collection = self.chroma_client.get_collection(name="fashion_collection")
        except Exception:
        
            collections = self.chroma_client.list_collections()
            if collections:
                self.collection = collections[0]
            else:
                self.collection = self.chroma_client.get_or_create_collection(name="fashion_collection")

    def search(self, query_text: str, k: int = 5):
        query_vector = self.extractor.extract_text_embedding(query_text)
        
        coarse_results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=Config.TOP_COARSE
        )
        
        candidates = []
        if coarse_results and coarse_results.get('ids') and len(coarse_results['ids']) > 0:
            ids = coarse_results['ids'][0]
            distances = coarse_results['distances'][0]
            metadatas = coarse_results['metadatas'][0]
            
            for i in range(len(ids)):
                dense_similarity = 1.0 - distances[i]
                img_path = metadatas[i]['image_path']
                
                rerank_score = self.reranker.compute_rerank_score(query_text, img_path)
                
                discrepancy = dense_similarity - rerank_score
                dynamic_penalty = 0.0
                
                if discrepancy > 0.40 and rerank_score < 0.30:
                    dynamic_penalty = discrepancy * 0.5 
                
                final_score = (Config.ALPHA * dense_similarity) + (Config.GAMMA * rerank_score) - dynamic_penalty
                
                candidates.append({
                    "id": ids[i],
                    "image_path": img_path,
                    "score": final_score
                })
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:k]