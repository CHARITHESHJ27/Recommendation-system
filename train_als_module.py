import os
import psycopg2
import pandas as pd
import pickle
from dotenv import load_dotenv
from implicit.als import AlternatingLeastSquares
from scipy import sparse

load_dotenv()

DB_PARAMS = {
    'dbname': os.getenv("DB_NAME"),
    'user': os.getenv("DB_USER"),
    'password': os.getenv("DB_PASSWORD"),
    'host': os.getenv("DB_HOST"),
    'port': os.getenv("DB_PORT")
}

ALS_MODEL_PATH = os.getenv("ALS_MODEL_PATH", "als_model.pkl")

def train_als_model():
    # Connect to DB
    conn = psycopg2.connect(**DB_PARAMS)
    cursor = conn.cursor()
    cursor.execute("SELECT user_id, product_id, activity_type FROM user_activity_log")
    rows = cursor.fetchall()
    conn.close()

    df = pd.DataFrame(rows, columns=['user_id', 'product_id', 'activity_type'])

    activity_weight = {'VIEW': 1.0, 'ADD_TO_CART': 3.0, 'PURCHASE': 5.0}
    df['score'] = df['activity_type'].map(activity_weight).fillna(0)
    df = df[df['score'] > 0]

    if df.empty:
        print(" No valid activity data found. ALS model not trained.")
        return

    # Map IDs
    user_ids = df['user_id'].unique()
    product_ids = df['product_id'].unique()
    user_id_map = {uid: idx for idx, uid in enumerate(user_ids)}
    product_id_map = {pid: idx for idx, pid in enumerate(product_ids)}
    df['user_idx'] = df['user_id'].map(user_id_map)
    df['product_idx'] = df['product_id'].map(product_id_map)

    # Create sparse matrix
    sparse_matrix = sparse.csr_matrix(
        (df['score'].values, (df['product_idx'].values, df['user_idx'].values)),
        shape=(len(product_ids), len(user_ids))
    )

    # Train ALS
    als_model = AlternatingLeastSquares(
        factors=50,
        regularization=0.01,
        iterations=20,
        calculate_training_loss=True,
        use_gpu=False
    )
    als_model.fit(sparse_matrix)

    # Save model
    with open(ALS_MODEL_PATH, "wb") as f:
        pickle.dump({
            "als_model": als_model,
            "user_id_map": user_id_map,
            "product_id_map": product_id_map
        }, f)

    print(f"✅ ALS model trained and saved at {ALS_MODEL_PATH}")

# Optional: allow running module directly
if __name__ == "__main__":
    train_als_model()
