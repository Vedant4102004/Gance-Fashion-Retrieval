import os

class Config:
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data", "raw_images")
    DB_PATH = os.path.join(BASE_DIR, "chroma_db")

    DENSE_MODEL_NAME = "patrickjohncyh/fashion-clip"
    
    RERANK_MODEL_NAME = "Salesforce/blip-itm-base-coco"
    TOP_COARSE = 100
    
    ALPHA = 0.4 
    GAMMA = 0.6  # Weight for Re-ranker Score