import psycopg2
import pandas as pd
import numpy as np
from scipy import sparse
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
from fastapi.responses import RedirectResponse
from contextlib import asynccontextmanager
import logging
from typing import List
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from rapidfuzz import fuzz, process
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import faiss
import redis
import pickle
import os
from dotenv import load_dotenv

# Import ALS training function
from train_als_module import train_als_model

# ----------------------
# Load .env
# ----------------------
load_dotenv()

# ----------------------
# Logging
# ----------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ----------------------
# Configuration
# ----------------------
API_KEY = os.getenv("API_KEY", "wymi-secret-key")
PORT = int(os.getenv("PORT", 8000))
ALS_MODEL_PATH = os.getenv("ALS_MODEL_PATH", "als_model.pkl")

DB_PARAMS = {
    'dbname': os.getenv("DB_NAME"),
    'user': os.getenv("DB_USER"),
    'password': os.getenv("DB_PASSWORD"),
    'host': os.getenv("DB_HOST"),
    'port': os.getenv("DB_PORT")
}

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    db=int(os.getenv("REDIS_DB", 0))
)

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

# ----------------------
# Globals
# ----------------------
data = {
    "products": pd.DataFrame(),
    "bert_model": None,
    "embeddings": None,
    "faiss_index": None
}

data_cf = {
    "als_model": None,
    "user_id_map": {},
    "product_id_map": {}
}

# ----------------------
# Models
# ----------------------
class Recommendation(BaseModel):
    product_id: str
    category: str
    material: str
    price: float
    predicted_rating: float

class RecommendationResponse(BaseModel):
    recommendations: List[Recommendation]
    suggestion: str | None = None

class SearchRequest(BaseModel):
    user_id: str
    query: str

class FeedbackRequest(BaseModel):
    user_id: str
    product_id: int
    rating: float

# ----------------------
# Authentication
# ----------------------
def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key and api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key

# ----------------------
# Load Data
# ----------------------
def load_data():
    logger.info("Loading products and embeddings...")

    # Create database if it doesn't exist
    try:
        conn = psycopg2.connect(**DB_PARAMS)
    except psycopg2.OperationalError as e:
        if "does not exist" in str(e):
            # Connect to default postgres database to create our database
            temp_params = DB_PARAMS.copy()
            temp_params['dbname'] = 'postgres'
            temp_conn = psycopg2.connect(**temp_params)
            temp_conn.autocommit = True
            temp_cursor = temp_conn.cursor()
            temp_cursor.execute(f"CREATE DATABASE {DB_PARAMS['dbname']}")
            temp_cursor.close()
            temp_conn.close()
            logger.info(f"Database '{DB_PARAMS['dbname']}' created")
            conn = psycopg2.connect(**DB_PARAMS)
        else:
            raise
    cursor = conn.cursor()
    
    # Tables should be created manually in DBeaver
    
    # Load products
    cursor.execute("SELECT id, category_id, metal_type, price FROM products")
    rows = cursor.fetchall()
    df_products = pd.DataFrame(rows, columns=['product_id', 'category_id', 'material', 'price'])
    data["products"] = df_products

    # Create embeddings for semantic search
    model = SentenceTransformer('all-MiniLM-L6-v2')
    data["bert_model"] = model
    texts = (df_products['material'].fillna('') + " " + df_products['category_id'].astype(str)).tolist()
    embeddings = model.encode(texts, show_progress_bar=False)
    data["embeddings"] = embeddings
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    data["faiss_index"] = index

    # Retrain ALS model on startup
    train_als_model()

    # Load ALS model
    if os.path.exists(ALS_MODEL_PATH):
        with open(ALS_MODEL_PATH, "rb") as f:
            als_data = pickle.load(f)
            data_cf["als_model"] = als_data["als_model"]
            data_cf["user_id_map"] = als_data["user_id_map"]
            data_cf["product_id_map"] = als_data["product_id_map"]
        logger.info(f"ALS model loaded from {ALS_MODEL_PATH}")
    else:
        logger.warning(f"ALS model file {ALS_MODEL_PATH} not found. Personalized recommendations will fallback.")

    cursor.close()
    conn.close()
    logger.info("Data loaded successfully.")

# ----------------------
# Hybrid Search
# ----------------------
def hybrid_search(query: str, top_k: int = 5):
    if data["products"].empty:
        return [], None

    tags = data['products']['material'].fillna('').tolist()
    fuzzy_scores = process.extract(query, tags, scorer=fuzz.token_sort_ratio, limit=top_k)
    fuzzy_ids = [i[2] for i in fuzzy_scores if i[1] >= 70]

    query_vector = data["bert_model"].encode([query])
    D, I = data["faiss_index"].search(np.array(query_vector), top_k)
    semantic_ids = I[0]

    all_ids = set(fuzzy_ids) | set(semantic_ids)
    matches = data["products"].iloc[list(all_ids)]

    recommendations = []
    for _, row in matches.iterrows():
        recommendations.append(Recommendation(
            product_id=str(row['product_id']),
            category=str(row['category_id']),
            material=row['material'],
            price=float(row['price']),
            predicted_rating=4.0
        ))
    return recommendations, None

# ----------------------
# ALS Recommendations
# ----------------------
def get_user_recommendations(user_id: str, top_k: int = 5):
    als_model = data_cf.get("als_model")
    df_products = data["products"]

    if als_model is None or df_products.empty:
        return [
            Recommendation(
                product_id=str(row['product_id']),
                category=str(row['category_id']),
                material=row['material'],
                price=float(row['price']),
                predicted_rating=4.5
            ) for _, row in df_products.head(top_k).iterrows()
        ]

    user_map = data_cf["user_id_map"]
    product_map = data_cf["product_id_map"]
    if user_id not in user_map:
        return [
            Recommendation(
                product_id=str(row['product_id']),
                category=str(row['category_id']),
                material=row['material'],
                price=float(row['price']),
                predicted_rating=4.0
            ) for _, row in df_products.head(top_k).iterrows()
        ]

    user_idx = user_map[user_id]
    recommended = als_model.recommend(user_idx, sparse.csr_matrix([]), N=top_k)
    reverse_product_map = {v: k for k, v in product_map.items()}
    recommendations = []

    for prod_idx, score in recommended:
        prod_id = reverse_product_map[prod_idx]
        row = df_products[df_products['product_id'] == prod_id].iloc[0]
        recommendations.append(Recommendation(
            product_id=str(row['product_id']),
            category=str(row['category_id']),
            material=row['material'],
            price=float(row['price']),
            predicted_rating=float(score)
        ))
    return recommendations

# ----------------------
# FastAPI App
# ----------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_data()
    yield

app = FastAPI(title="WYMI Recommendation System", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    return {"status": "Recommendation API running"}

@app.post("/search", response_model=RecommendationResponse)
def search(req: SearchRequest, api_key: str = Depends(verify_api_key)):
    recs, suggestion = hybrid_search(req.query)
    return {"recommendations": recs, "suggestion": suggestion}

@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def recommendations(user_id: str, api_key: str = Depends(verify_api_key)):
    recs = get_user_recommendations(user_id)
    return {"recommendations": recs, "suggestion": "Top recommendations for user"}

@app.get("/product/{product_id}", response_model=Recommendation)
def product_detail(product_id: int, api_key: str = Depends(verify_api_key)):
    df = data["products"]
    row = df[df['product_id'] == product_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    row = row.iloc[0]
    return Recommendation(
        product_id=str(row['product_id']),
        category=str(row['category_id']),
        material=row['material'],
        price=float(row['price']),
        predicted_rating=4.0
    )

@app.get("/products", response_model=RecommendationResponse)
def get_products(api_key: str = Depends(verify_api_key)):
    df = data["products"]
    if df.empty:
        return {"recommendations": [], "suggestion": "No products available"}
    recs = [
        Recommendation(
            product_id=str(row['product_id']),
            category=str(row['category_id']),
            material=row['material'],
            price=float(row['price']),
            predicted_rating=4.0
        )
        for _, row in df.iterrows()
    ]
    return {"recommendations": recs, "suggestion": "All products"}

@app.post("/feedback")
def feedback(req: FeedbackRequest, api_key: str = Depends(verify_api_key)):
    key = f"user:{req.user_id}:feedback"
    feedback_list = redis_client.get(key)
    if feedback_list:
        feedback_list = pickle.loads(feedback_list)
    else:
        feedback_list = []
    feedback_list.append({"product_id": req.product_id, "rating": req.rating})
    redis_client.set(key, pickle.dumps(feedback_list))
    return {"status": "Feedback recorded"}

# ----------------------
# Run App
# ----------------------
if __name__ == '__main__':
    logger.info(f"Starting server: http://localhost:{PORT}/docs")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
