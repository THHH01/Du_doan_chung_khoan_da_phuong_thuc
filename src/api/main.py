import logging
import os
import sys
from fastapi import FastAPI, HTTPException
import pandas as pd
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
from vnstock import Vnstock
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# TẮT CẢNH BÁO CỦA TENSORFLOW CHO TERMINAL SẠCH ĐẸP
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' 

# Chỉ đường cho Python tìm thấy thư mục features chứa RAG
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from features.rag_service import RAGExplainer
from features.news_scraper import crawl_news_for_ticker

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Hệ thống Dự đoán Chứng khoán AI")

MODEL_PATH = Path("../../models/saved/multimodal_lstm.keras")
DATA_DIR = Path("../../data")

ai_model = None
rag_bot = None

# BẢO DÁN API KEY MỚI (ĐÃ TẠO LẠI) VÀO ĐÂY NHÉ:
API_KEY = ""

today_str = datetime.now().strftime('%Y-%m-%d')

@app.on_event("startup")
async def startup_event():
    global ai_model, rag_bot
    try:
        ai_model = load_model(MODEL_PATH)
        rag_bot = RAGExplainer(api_key=API_KEY)
        logger.info("✅ Hệ thống AI và RAG đã khởi động!")
    except Exception as e:
        logger.error(f"❌ Lỗi khởi động: {e}")

@app.get("/predict/{ticker}")
def predict_stock_price(ticker: str, date: str = today_str):
    if ai_model is None:
        raise HTTPException(status_code=500, detail="Mô hình AI chưa sẵn sàng.")
        
    try:
        price_file = DATA_DIR / "raw" / f"{ticker}_historical_{date}.csv"
        sentiment_file = DATA_DIR / "processed" / f"scored_news_{date}.csv"
        
        if not price_file.exists():
            end_date_obj = datetime.strptime(date, '%Y-%m-%d')
            start_date_obj = end_date_obj - timedelta(days=150)
            start_str = start_date_obj.strftime('%Y-%m-%d')
            
            stock = Vnstock().stock(symbol=ticker.upper(), source='VCI')
            df_new = stock.quote.history(start=start_str, end=date)
            df_new.to_csv(price_file, index=False)
            df_price = df_new
        else:
            df_price = pd.read_csv(price_file)
        
        # --- BẢN VÁ LỖI XUYÊN KHÔNG (DATA LEAKAGE) ---
        if 'time' in df_price.columns:
            df_price['time'] = pd.to_datetime(df_price['time'])
            target_date_obj = pd.to_datetime(date)
            
            # ÉP BUỘC: AI chỉ được nhìn thấy dữ liệu TRƯỚC cái ngày người dùng chọn
            df_filtered = df_price[df_price['time'] < target_date_obj].copy()
        else:
            df_filtered = df_price.copy()

        if df_filtered.empty or len(df_filtered) < 60:
             raise ValueError(f"Không đủ dữ liệu 60 ngày trước mốc {date} để AI hoạt động.")
             
        recent_data = df_filtered.tail(60)[['close', 'volume']].copy()
        # ---------------------------------------------
        
        # KIỂM TRA VÀ TỰ ĐỘNG CÀO TIN TỨC
        sentiment_val = 0
        if sentiment_file.exists():
            df_sent = pd.read_csv(sentiment_file)
            sentiment_val = df_sent['sentiment_score'].mean()
        else:
            logger.info(f"Chưa có file tin tức ngày {date}. Đang kích hoạt bot tự động cào tin...")
            try:
                crawl_news_for_ticker(ticker.upper(), sentiment_file)
                df_sent = pd.read_csv(sentiment_file)
                sentiment_val = df_sent['sentiment_score'].mean()
            except Exception as e:
                logger.error(f"Lỗi khi xử lý file tin sau cào: {e}")
                sentiment_val = 0
                
        recent_data['sentiment_score'] = sentiment_val
        
        # --- BẢN VÁ LỖI SCALER (HỌC TOÀN BỘ DỮ LIỆU) ---
        # 1. Lấy toàn bộ dữ liệu (tối đa 150 ngày) để Scaler học biên độ giá
        df_for_scaler = df_filtered[['close', 'volume']].copy()
        df_for_scaler['sentiment_score'] = sentiment_val 
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(df_for_scaler.values) # Ép Scaler học "bức tranh lớn"
        
        # 2. Áp dụng chuẩn Scaler đó cho 60 ngày cuối cùng
        scaled_features = scaler.transform(recent_data.values)
        ai_input = np.array([scaled_features])
        # -----------------------------------------------
        
        prediction_scaled = ai_model.predict(ai_input, verbose=0)
        
        dummy_array = np.zeros((1, 3))
        dummy_array[0, 0] = prediction_scaled[0][0] 
        real_price = scaler.inverse_transform(dummy_array)[0, 0]
        
        # --- BẢN VÁ LỖI LÀM TRÒN ---
        # Bỏ "-1", đổi thành "1" để lấy 1 chữ số thập phân, giữ lại độ nhiễu tự nhiên của giá
        final_price = round(float(real_price), 1) 
        # ---------------------------
        
        # Lấy lịch sử 5 ngày TRƯỚC mốc dự đoán để vẽ biểu đồ cho mượt
        historical_5_days = df_filtered.tail(5)[['time', 'close']].copy()
        historical_5_days['time'] = historical_5_days['time'].dt.strftime('%Y-%m-%d')
        historical_5_days = historical_5_days.rename(columns={'time': 'date', 'close': 'price_k'})
        history_list = historical_5_days.to_dict(orient='records')
        
        # --- GỌI RAG LLM ĐỂ LẤY LỜI GIẢI THÍCH ---
        explanation = rag_bot.get_explanation(ticker.upper(), float(final_price), float(sentiment_val))
        
        return {
            "developer": "Nguyễn Thái Học",
            "ticker": ticker.upper(),
            "target_date": date,
            "prediction": {
                "predicted_price_k": float(final_price),
                "market_sentiment_score": round(sentiment_val, 4)
            },
            "recent_history": history_list,
            "explanation": explanation,
            "status": "success"
        }
        
    except Exception as e:
        logger.error(f"Lỗi API: {e}")
        raise HTTPException(status_code=500, detail=str(e))