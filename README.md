# Jewelry E-commerce Recommendation System

A FastAPI-based recommendation system for jewelry products using machine learning algorithms including collaborative filtering, content-based filtering, and hybrid search.

## Features

- **Hybrid Search**: Combines fuzzy matching and semantic search using BERT embeddings
- **Collaborative Filtering**: ALS matrix factorization for personalized recommendations
- **Content-Based Filtering**: Semantic product matching based on metal type and categories
- **Real-time Feedback**: Redis-based user feedback storage
- **Auto Database Setup**: Connects to PostgreSQL database automatically

## Tech Stack

- **Backend**: FastAPI, Python 3.8+
- **Database**: PostgreSQL with UUID support
- **ML Libraries**: scikit-learn, implicit, sentence-transformers, faiss
- **Cache**: Redis
- **Search**: RapidFuzz for fuzzy matching

## Quick Start

### 1. Install Dependencies
```bash
pip install fastapi uvicorn psycopg2 pandas numpy scipy sentence-transformers faiss-cpu redis rapidfuzz python-dotenv pydantic implicit
```

### 2. Database Setup
1. **Create Database in DBeaver**:
   - Connect to PostgreSQL
   - Create database named `deak`

2. **Run SQL Script**:
   - Open `dbeaver_large_dataset.sql` in DBeaver
   - Execute the script to create tables and insert 50+ jewelry products

### 3. Environment Configuration
Update `.env` file:
```env
DB_NAME=deak
DB_USER=postgres
DB_PASSWORD=your_password_here
DB_HOST=localhost
DB_PORT=5432
API_KEY=wymi-secret-key
PORT=8000
```

### 4. Start the Application
```bash
python recommendation_api_fastapi.py
```

### 5. Access API
- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

## API Endpoints

### Product Endpoints
- `GET /products` - Get all jewelry products
- `GET /product/{product_id}` - Get specific product details

### Recommendation Endpoints
- `GET /recommendations/{user_id}` - Get personalized recommendations
- `POST /search` - Hybrid product search

### User Interaction
- `POST /feedback` - Record user feedback and ratings

## Database Schema

### Tables
- **categories**: Jewelry categories (Necklaces, Rings, Earrings, etc.)
- **products**: Product catalog with metal types, prices, descriptions
- **user_activity_log**: User interactions (VIEW, ADD_TO_CART, PURCHASE)
- **reviews**: Product reviews and ratings
- **order_item**: Purchase history

### Sample Data
- 50+ jewelry products across 8 categories
- 100+ user activities for ML training
- 50+ product reviews with ratings

## Machine Learning Models

### 1. ALS Collaborative Filtering
- Uses user activity data (VIEW=1.0, ADD_TO_CART=3.0, PURCHASE=5.0)
- Trains on user-product interaction matrix
- Provides personalized recommendations

### 2. Content-Based Filtering
- BERT embeddings for semantic similarity
- Matches products based on metal type and category
- Handles cold start problems

### 3. Hybrid Search
- Combines fuzzy string matching with semantic search
- Uses FAISS for efficient similarity search
- Provides relevant results for product queries

## Testing the System

### Sample Users
Test with existing users: `user1`, `user2`, `user3`, `user4`, `user5`

### Example API Calls

**Get Recommendations:**
```bash
GET /recommendations/user1
```

**Search Products:**
```bash
POST /search
{
  "user_id": "user1",
  "query": "gold necklace"
}
```

**Add Feedback:**
```bash
POST /feedback
{
  "user_id": "user1",
  "product_id": "uuid-here",
  "rating": 4.5
}
```

## Project Structure

```
├── recommendation_api_fastapi.py  # Main FastAPI application
├── train_als_module.py           # ALS model training
├── insert_order.py               # Order management API
├── dbeaver_large_dataset.sql     # Database setup script
├── .env                          # Environment variables
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Requirements

- Python 3.8+
- PostgreSQL 12+
- Redis (optional, for feedback storage)
- 2GB+ RAM (for ML models)

## Troubleshooting

### Common Issues

1. **Database Connection Error**:
   - Verify PostgreSQL is running
   - Check credentials in `.env` file
   - Ensure database `deak` exists

2. **Missing Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Model Training Issues**:
   - Ensure user_activity_log table has data
   - Check activity types: VIEW, ADD_TO_CART, PURCHASE

### Performance Tips

- Set `OPENBLAS_NUM_THREADS=1` to avoid threading conflicts
- Use Redis for caching frequent recommendations
- Consider GPU acceleration for large datasets

## Contributing

1. Fork the repository
2. Create feature branch
3. Add tests for new features
4. Submit pull request

## License

MIT License - see LICENSE file for details