from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, hashlib
import numpy as np
import pandas as pd
import redis
import mysql.connector
from fastapi.middleware.cors import CORSMiddleware


# =====================
# Load model & threshold
# =====================
model = joblib.load("model.pkl")
threshold = joblib.load("threshold.pkl")

# =====================
# Redis cache
# =====================
cache = redis.Redis(
    host='redis-10143.crce179.ap-south-1-1.ec2.redns.redis-cloud.com',
    port=10143,
    decode_responses=True,
    username="default",
    password="6LtIpLEKHRSuWtPyWhyr7lu7Vxp31W2q",
)

# =====================
# MySQL connection
# =====================
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Messipratham30",
    database="fraud_db"
)
cursor = db.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    transaction_hash VARCHAR(255) UNIQUE,
    fraud_probability FLOAT,
    prediction INT
)
""")
db.commit()

# =====================
# FastAPI app
# =====================
app = FastAPI(title="Credit Card Fraud Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # frontend origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================
# Request Body Model
# =====================
class Transaction(BaseModel):
    features: list[float]

# =====================
# Predict Endpoint
# =====================
@app.post("/predict")
def predict(transaction: Transaction):
    try:
        features = np.array(transaction.features).reshape(1, -1)

        # Create hash for caching
        features_str = ",".join(map(str, features.flatten()))
        transaction_hash = hashlib.md5(features_str.encode()).hexdigest()

        # Check Redis cache
        cached = cache.get(transaction_hash)
        if cached:
            result = eval(cached)
        else:
            # Convert to DataFrame for model
            feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
            X_input = pd.DataFrame(features, columns=feature_names)

            # Predict
            y_proba = model.predict_proba(X_input)[:, 1][0]
            y_pred = int(y_proba >= threshold)
            result = {"fraud_probability": float(y_proba), "prediction": y_pred}

            # Save in Redis (expire in 1 hour)
            cache.setex(transaction_hash, 3600, str(result))

            # Save in MySQL
            cursor.execute("""
                INSERT INTO transactions (transaction_hash, fraud_probability, prediction)
                VALUES (%s, %s, %s)
                ON DUPLICATE KEY UPDATE fraud_probability=%s, prediction=%s
            """, (transaction_hash, float(y_proba), y_pred, float(y_proba), y_pred))
            db.commit()

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =====================
# Optional root endpoint
# =====================
@app.get("/")
def root():
    return {"message": "Credit Card Fraud Detection API is running"}
