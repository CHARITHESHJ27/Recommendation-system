import numpy as np
from rapidfuzz import fuzz, process
from sentence_transformers import SentenceTransformer
import faiss
from models import Recommendation

class SearchEngine:
    def __init__(self):
        self.bert_model = None
        self.embeddings = None
        self.faiss_index = None
        self.products = None
    
    def initialize(self, products_df):
        """Initialize search engine with product data"""
        self.products = products_df
        if products_df.empty:
            return
            
        self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
        texts = (products_df['material'].fillna('') + " " + products_df['category_id'].astype(str)).tolist()
        self.embeddings = self.bert_model.encode(texts, show_progress_bar=False)
        self.faiss_index = faiss.IndexFlatL2(self.embeddings.shape[1])
        self.faiss_index.add(np.array(self.embeddings))
    
    def hybrid_search(self, query: str, top_k: int = 5):
        """Perform hybrid search using fuzzy matching and semantic search"""
        if self.products is None or self.products.empty:
            return [], None

        tags = self.products['material'].fillna('').tolist()
        fuzzy_scores = process.extract(query, tags, scorer=fuzz.token_sort_ratio, limit=top_k)
        fuzzy_ids = [i[2] for i in fuzzy_scores if i[1] >= 70]

        query_vector = self.bert_model.encode([query])
        D, I = self.faiss_index.search(np.array(query_vector), top_k)
        semantic_ids = I[0]

        all_ids = set(fuzzy_ids) | set(semantic_ids)
        matches = self.products.iloc[list(all_ids)]

        recommendations = []
        for _, row in matches.iterrows():
            recommendations.append(Recommendation(
                product_id=row['product_id'],
                category=str(row['category_id']),
                material=row['material'],
                price=float(row['price']),
                predicted_rating=4.0
            ))
        return recommendations, None