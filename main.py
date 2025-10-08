from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import RedirectResponse
from contextlib import asynccontextmanager
import logging
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

from config import PORT
from models import *
from auth import verify_api_key
from database import create_database_and_tables, load_products
from search_engine import SearchEngine
from recommender import ALSRecommender
from feedback_service import record_feedback
from train_als_module import train_als_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global instances
search_engine = SearchEngine()
als_recommender = ALSRecommender()
products_df = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global products_df
    logger.info("Starting up...")
    
    create_database_and_tables()
    products_df = load_products()
    search_engine.initialize(products_df)
    
    train_als_model()
    als_recommender.load_model()
    
    logger.info("Startup complete")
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
    recs, suggestion = search_engine.hybrid_search(req.query)
    return {"recommendations": recs, "suggestion": suggestion}

@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
def recommendations(user_id: str, api_key: str = Depends(verify_api_key)):
    recs = als_recommender.get_recommendations(user_id, products_df)
    return {"recommendations": recs, "suggestion": "Top recommendations for user"}

@app.get("/product/{product_id}", response_model=Recommendation)
def product_detail(product_id: int, api_key: str = Depends(verify_api_key)):
    row = products_df[products_df['product_id'] == product_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    row = row.iloc[0]
    return Recommendation(
        product_id=row['product_id'],
        category=str(row['category_id']),
        material=row['material'],
        price=float(row['price']),
        predicted_rating=4.0
    )

@app.get("/products", response_model=RecommendationResponse)
def get_products(api_key: str = Depends(verify_api_key)):
    if products_df.empty:
        return {"recommendations": [], "suggestion": "No products available"}
    recs = [
        Recommendation(
            product_id=row['product_id'],
            category=str(row['category_id']),
            material=row['material'],
            price=float(row['price']),
            predicted_rating=4.0
        )
        for _, row in products_df.iterrows()
    ]
    return {"recommendations": recs, "suggestion": "All products"}

@app.post("/feedback")
def feedback(req: FeedbackRequest, api_key: str = Depends(verify_api_key)):
    return record_feedback(req.user_id, req.product_id, req.rating)

if __name__ == '__main__':
    logger.info(f"Starting server: http://localhost:{PORT}/docs")
    uvicorn.run(app, host="0.0.0.0", port=PORT)