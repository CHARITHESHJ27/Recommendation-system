import redis
import pickle
import os

redis_client = redis.Redis(
    host=os.getenv("REDIS_HOST", "localhost"),
    port=int(os.getenv("REDIS_PORT", 6379)),
    db=int(os.getenv("REDIS_DB", 0))
)

def record_feedback(user_id: str, product_id: int, rating: float):
    """Record user feedback in Redis"""
    key = f"user:{user_id}:feedback"
    feedback_list = redis_client.get(key)
    if feedback_list:
        feedback_list = pickle.loads(feedback_list)
    else:
        feedback_list = []
    feedback_list.append({"product_id": product_id, "rating": rating})
    redis_client.set(key, pickle.dumps(feedback_list))
    return {"status": "Feedback recorded"}