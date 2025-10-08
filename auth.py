from fastapi import HTTPException, Depends
from fastapi.security import APIKeyHeader
from config import API_KEY

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def verify_api_key(api_key: str = Depends(api_key_header)):
    if api_key and api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key