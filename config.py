import os
from dotenv import load_dotenv

load_dotenv()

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