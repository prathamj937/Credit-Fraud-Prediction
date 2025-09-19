# 💳 Credit Card Fraud Detection System

An **end-to-end fraud detection system** built using **Machine Learning, FastAPI, Redis, MySQL, and React**.  
It allows users to input transaction details, runs them through a trained ML model, and returns a fraud probability & prediction (fraudulent vs legitimate).

---

## 🚀 Features
- ✅ **Machine Learning Model** trained on the Credit Card Fraud dataset.  
- ✅ **FastAPI Backend** for serving predictions.  
- ✅ **Redis Caching** to avoid recomputation for duplicate transactions.  
- ✅ **MySQL Database** for logging transactions.  
- ✅ **React Frontend** for a user-friendly interface.  

---

## 📊 Model Approach
- **Dataset**: [Kaggle Credit Card Fraud Detection Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)  
- **Preprocessing**: Scaled features (`Time`, `V1`–`V28`, `Amount`).  
- **Model**: Trained using **XGBoost**.  
- **Imbalance Handling**: Used `scale_pos_weight` in XGBoost.  
- **Prediction Logic**:
  - Model outputs fraud probability (`y_proba`).  
  - If `y_proba >= threshold`, transaction is **fraud (1)**.  
  - Otherwise, **legitimate (0)**.  

---

## 🗄️ Redis Caching
- Each transaction is **hashed** (MD5 of feature values).  
- Before predicting, backend checks Redis:  
  - 🔹 If found → returns cached result.  
  - 🔹 If not → runs model, stores result in Redis (TTL = 1 hour).  

---

## 🗃️ MySQL Integration
- Transactions are logged for auditing & analytics.  

### Table Schema
```sql
CREATE TABLE IF NOT EXISTS transactions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    transaction_hash VARCHAR(255) UNIQUE,
    fraud_probability FLOAT,
    prediction INT
);

⚡ FastAPI Backend
Endpoint

POST /predict → Accepts JSON with a 30-value feature array.

Example Request
{
  "features": [
    406.0, -2.312226542, 1.951992011, -1.609850732, 3.997905587,
    -0.522187865, -1.426545319, -2.537387306, 1.391657248, -2.770089277,
    -2.772272145, 3.202033207, -2.899907388, -0.595221881, -4.289253782,
    0.38972412, -1.14074718, -2.830055675, -0.016822468, 0.416955705,
    0.126910559, -0.422187982, -1.907107476, -1.698641626, -2.146794277,
    -0.852807014, -0.909412262, -1.689604367, -1.603422753, 0.01
  ]
}

Example Response
{
  "fraud_probability": 0.92,
  "prediction": 1
}

💻 React Frontend

Paste JSON input into a text area.

Click Predict → Sends request to FastAPI backend.

Displays fraud probability and prediction result.

🔧 Setup Instructions
1️⃣ Clone Repository
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection

2️⃣ Backend Setup
cd backend
pip install -r requirements.txt
uvicorn app:app --reload

3️⃣ MySQL Setup
CREATE DATABASE fraud_db;


Update MySQL credentials in app.py.

4️⃣ Redis Setup

Use Redis Cloud
 or install locally.

Update Redis credentials in app.py.

5️⃣ Frontend Setup
cd frontend
npm install
npm start

📌 Tech Stack

Machine Learning: XGBoost / Scikit-learn

Backend: FastAPI

Database: MySQL

Cache: Redis

Frontend: React

📈 Future Improvements

🔹 Add JWT Authentication for secure access.

🔹 Build Admin Dashboard with fraud statistics.

🔹 Deploy full stack with Docker Compose (MySQL + Redis + Backend + Frontend).

🤝 Contributing

Pull requests are welcome! For major changes, open an issue first to discuss what you’d like to improve.