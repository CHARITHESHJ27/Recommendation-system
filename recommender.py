import pickle
import os
from scipy import sparse
from models import Recommendation
from config import ALS_MODEL_PATH
from train_als_module import train_als_model

class ALSRecommender:
    def __init__(self):
        self.als_model = None
        self.user_id_map = {}
        self.product_id_map = {}
    
    def load_model(self):
        """Load ALS model from file"""
        if os.path.exists(ALS_MODEL_PATH):
            with open(ALS_MODEL_PATH, "rb") as f:
                als_data = pickle.load(f)
                self.als_model = als_data["als_model"]
                self.user_id_map = als_data["user_id_map"]
                self.product_id_map = als_data["product_id_map"]
            return True
        return False
    
    def get_recommendations(self, user_id: str, products_df, top_k: int = 5):
        """Get personalized recommendations for user"""
        if self.als_model is None or products_df.empty:
            return [
                Recommendation(
                    product_id=row['product_id'],
                    category=str(row['category_id']),
                    material=row['material'],
                    price=float(row['price']),
                    predicted_rating=4.5
                ) for _, row in products_df.head(top_k).iterrows()
            ]

        if user_id not in self.user_id_map:
            return [
                Recommendation(
                    product_id=row['product_id'],
                    category=str(row['category_id']),
                    material=row['material'],
                    price=float(row['price']),
                    predicted_rating=4.0
                ) for _, row in products_df.head(top_k).iterrows()
            ]

        user_idx = self.user_id_map[user_id]
        recommended = self.als_model.recommend(user_idx, sparse.csr_matrix([]), N=top_k)
        reverse_product_map = {v: k for k, v in self.product_id_map.items()}
        recommendations = []

        for prod_idx, score in recommended:
            prod_id = reverse_product_map[prod_idx]
            row = products_df[products_df['product_id'] == prod_id].iloc[0]
            recommendations.append(Recommendation(
                product_id=row['product_id'],
                category=str(row['category_id']),
                material=row['material'],
                price=float(row['price']),
                predicted_rating=float(score)
            ))
        return recommendations