from fastapi import FastAPI, APIRouter, HTTPException
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import uuid
from datetime import datetime
import asyncio
from emergentintegrations.llm.chat import LlmChat, UserMessage
import json
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import ta
import subprocess
import tempfile
import sys
import io
from contextlib import redirect_stdout, redirect_stderr

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

app = FastAPI(title="AI Financial Market Analysis Platform")
api_router = APIRouter(prefix="/api")

# AI Chat Setup
GOOGLE_API_KEY = os.environ.get('GOOGLE_API_KEY')

class ModelRequest(BaseModel):
    model_type: str  # LSTM, BiGRU, CNN, Attention, etc.
    market_type: str  # stocks, forex, crypto, commodities
    prediction_horizon: int  # days
    features: List[str]  # price, volume, indicators
    data_period: str  # 1y, 2y, 5y
    
class ModelRecommendation(BaseModel):
    model_type: str
    architecture: Dict[str, Any]
    hyperparameters: Dict[str, Any]
    feature_engineering: List[str]
    data_preprocessing: Dict[str, Any]
    performance_estimate: Dict[str, float]
    reasoning: str

class ChatMessage(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    context: Optional[Dict[str, Any]] = None

class ChatSession(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    title: str
    messages: List[ChatMessage] = []
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    model_context: Dict[str, Any] = {}  # Store model discussions and decisions

class CodeExecutionRequest(BaseModel):
    code: str
    session_id: str
    context: Optional[Dict[str, Any]] = None

class CodeExecutionResult(BaseModel):
    success: bool
    output: str
    error: Optional[str] = None
    execution_time: float
    session_id: str

class TrainingRequest(BaseModel):
    symbol: str
    model_configuration: Dict[str, Any]
    training_params: Dict[str, Any]

class MarketData(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    symbol: str
    data: List[Dict[str, Any]]
    processed_data: Optional[List[Dict[str, Any]]] = None
    features: List[str]
    target: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

async def get_ai_recommendation(request: ModelRequest) -> str:
    """Get AI-powered model recommendation"""
    try:
        chat = LlmChat(
            api_key=GOOGLE_API_KEY,
            session_id=f"model_advisor_{uuid.uuid4()}",
            system_message="""You are an expert AI consultant specializing in financial market prediction using deep learning models. 
            You have extensive knowledge of LSTM, BiGRU, CNN, Attention mechanisms, and their optimal configurations for financial data.
            
            Provide detailed, technical recommendations including:
            1. Optimal model architecture (layers, units, activation functions)
            2. Best hyperparameters (learning rate, batch size, epochs, dropout)
            3. Feature engineering strategies specific to financial data
            4. Data preprocessing techniques
            5. Performance expectations and reasoning
            
            Always respond in JSON format with structured recommendations."""
        ).with_model("gemini", "gemini-2.0-flash")
        
        prompt = f"""
        Analyze this request for financial market prediction and provide the best model configuration:
        
        Model Type: {request.model_type}
        Market: {request.market_type}
        Prediction Horizon: {request.prediction_horizon} days
        Features: {', '.join(request.features)}
        Data Period: {request.data_period}
        
        Please provide a comprehensive recommendation in JSON format with these keys:
        - architecture: detailed model structure
        - hyperparameters: optimal training parameters
        - feature_engineering: recommended features and transformations
        - data_preprocessing: scaling and preparation methods
        - performance_estimate: expected metrics (accuracy, RMSE, etc.)
        - reasoning: detailed explanation of choices
        """
        
        user_message = UserMessage(text=prompt)
        response = await chat.send_message(user_message)
        return response
        
    except Exception as e:
        logging.error(f"AI recommendation error: {e}")
        return f"Error getting AI recommendation: {str(e)}"

def fetch_market_data(symbol: str, period: str = "1y") -> pd.DataFrame:
    """Fetch market data using yfinance"""
    try:
        ticker = yf.Ticker(symbol)
        data = ticker.history(period=period)
        return data
    except Exception as e:
        logging.error(f"Data fetch error: {e}")
        raise HTTPException(status_code=400, detail=f"Could not fetch data for {symbol}")

def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators and features"""
    try:
        # Price-based features
        data['returns'] = data['Close'].pct_change()
        data['log_returns'] = np.log(data['Close'] / data['Close'].shift(1))
        data['volatility'] = data['returns'].rolling(window=20).std()
        
        # Technical indicators
        data['sma_20'] = ta.trend.sma_indicator(data['Close'], window=20)
        data['sma_50'] = ta.trend.sma_indicator(data['Close'], window=50)
        data['ema_12'] = ta.trend.ema_indicator(data['Close'], window=12)
        data['ema_26'] = ta.trend.ema_indicator(data['Close'], window=26)
        
        # MACD
        data['macd'] = ta.trend.macd_diff(data['Close'])
        data['macd_signal'] = ta.trend.macd_signal(data['Close'])
        
        # RSI
        data['rsi'] = ta.momentum.rsi(data['Close'])
        
        # Bollinger Bands
        bb = ta.volatility.BollingerBands(data['Close'])
        data['bb_upper'] = bb.bollinger_hband()
        data['bb_lower'] = bb.bollinger_lband()
        data['bb_width'] = data['bb_upper'] - data['bb_lower']
        
        # Volume indicators
        data['volume_sma'] = data['Volume'].rolling(window=20).mean()
        data['obv'] = ta.volume.on_balance_volume(data['Close'], data['Volume'])
        
        # Price position
        data['price_position'] = (data['Close'] - data['Low']) / (data['High'] - data['Low'])
        
        # Market regime
        data['trend'] = np.where(data['sma_20'] > data['sma_50'], 1, 0)
        
        return data.dropna()
        
    except Exception as e:
        logging.error(f"Feature engineering error: {e}")
        raise HTTPException(status_code=500, detail="Feature engineering failed")

@api_router.post("/recommend-model", response_model=Dict[str, Any])
async def recommend_model(request: ModelRequest):
    """Get AI-powered model recommendation"""
    try:
        recommendation = await get_ai_recommendation(request)
        
        # Store recommendation in database
        rec_doc = {
            "id": str(uuid.uuid4()),
            "request": request.dict(),
            "recommendation": recommendation,
            "timestamp": datetime.utcnow()
        }
        await db.recommendations.insert_one(rec_doc)
        
        return {
            "status": "success",
            "recommendation": recommendation,
            "id": rec_doc["id"]
        }
        
    except Exception as e:
        logging.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/prepare-data")
async def prepare_data(symbol: str, period: str = "1y", features: List[str] = None):
    """Prepare and engineer market data"""
    try:
        # Fetch raw data
        raw_data = fetch_market_data(symbol, period)
        
        # Engineer features
        processed_data = engineer_features(raw_data)
        
        # Select features if specified
        if features:
            available_features = [col for col in features if col in processed_data.columns]
            if available_features:
                processed_data = processed_data[available_features + ['Close']]
        
        # Convert to format suitable for ML
        data_dict = processed_data.to_dict('records')
        
        # Store in database
        market_data = MarketData(
            symbol=symbol,
            data=data_dict,
            features=list(processed_data.columns),
            target='Close'
        )
        
        await db.market_data.insert_one(market_data.dict())
        
        return {
            "status": "success",
            "symbol": symbol,
            "data_points": len(data_dict),
            "features": list(processed_data.columns),
            "sample_data": data_dict[:5],
            "id": market_data.id
        }
        
    except Exception as e:
        logging.error(f"Data preparation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.post("/train-model")
async def train_model(request: TrainingRequest):
    """Start model training (simulated for MVP)"""
    try:
        # Get prepared data
        data_doc = await db.market_data.find_one({"symbol": request.symbol})
        if not data_doc:
            raise HTTPException(status_code=404, detail="Data not found. Please prepare data first.")
        
        # Simulate training process
        training_result = {
            "status": "training_started",
            "symbol": request.symbol,
            "model_type": request.model_configuration.get("model_type", "unknown"),
            "training_id": str(uuid.uuid4()),
            "estimated_time": "15-30 minutes",
            "progress": 0
        }
        
        # Store training job
        await db.training_jobs.insert_one({
            "id": training_result["training_id"],
            "symbol": request.symbol,
            "config": request.model_configuration,
            "params": request.training_params,
            "status": "started",
            "created_at": datetime.utcnow()
        })
        
        return training_result
        
    except Exception as e:
        logging.error(f"Training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/training-status/{training_id}")
async def get_training_status(training_id: str):
    """Get training job status"""
    try:
        job = await db.training_jobs.find_one({"id": training_id})
        if not job:
            raise HTTPException(status_code=404, detail="Training job not found")
        
        # Simulate progress
        import random
        progress = random.randint(10, 95)
        
        return {
            "training_id": training_id,
            "status": "training" if progress < 95 else "completed",
            "progress": progress,
            "symbol": job["symbol"],
            "model_type": job["config"].get("model_type", "unknown")
        }
        
    except Exception as e:
        logging.error(f"Status check error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@api_router.get("/models")
async def get_available_models():
    """Get list of supported models"""
    return {
        "models": [
            {
                "name": "LSTM",
                "type": "Recurrent Neural Network",
                "best_for": ["Time series prediction", "Sequential data"],
                "complexity": "Medium"
            },
            {
                "name": "BiGRU",
                "type": "Bidirectional Gated Recurrent Unit",
                "best_for": ["Complex temporal patterns", "Long sequences"],
                "complexity": "High"
            },
            {
                "name": "CNN",
                "type": "Convolutional Neural Network",
                "best_for": ["Pattern recognition", "Short-term prediction"],
                "complexity": "Medium"
            },
            {
                "name": "Attention",
                "type": "Attention Mechanism",
                "best_for": ["Long-range dependencies", "Complex relationships"],
                "complexity": "High"
            },
            {
                "name": "Transformer",
                "type": "Self-Attention Architecture",
                "best_for": ["Multi-variate prediction", "Complex patterns"],
                "complexity": "Very High"
            }
        ]
    }

@api_router.get("/recommendations")
async def get_recommendations():
    """Get recent recommendations"""
    try:
        recommendations = await db.recommendations.find().sort("timestamp", -1).limit(10).to_list(10)
        return {"recommendations": recommendations}
    except Exception as e:
        logging.error(f"Get recommendations error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Include the router in the main app
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()