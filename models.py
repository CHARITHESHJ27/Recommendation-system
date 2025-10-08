from pydantic import BaseModel
from typing import List

class Recommendation(BaseModel):
    product_id: int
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