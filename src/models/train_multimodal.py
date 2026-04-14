import logging
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Cấu hình Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)

class MultimodalStockPredictor:
    """
    Class lắp ráp Dữ liệu Giá (Time-series) và Điểm Cảm xúc (NLP) 
    để huấn luyện mô hình dự đoán AI (LSTM).
    """
    def __init__(self, data_dir: str = "../../data"):
        self.raw_dir = Path(data_dir) / "raw"
        self.processed_dir = Path(data_dir) / "processed"
        self.model_dir = Path("../../models/saved") # Nơi lưu mô hình sau khi học xong
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Công cụ rập khuôn dữ liệu (Đưa các con số bự về khoảng 0-1 để AI dễ học)
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def merge_features(self, price_file: str, sentiment_file: str) -> pd.DataFrame:
        """Ghép nối 2 luồng dữ liệu (Đa phương thức)"""
        logger.info("Bắt đầu hợp nhất dữ liệu Đa phương thức...")
        
        try:
            # 1. Đọc dữ liệu giá
            df_price = pd.read_csv(self.raw_dir / price_file)
            df_price['time'] = pd.to_datetime(df_price['time']).dt.date
            
            # 2. Đọc dữ liệu cảm xúc báo chí
            df_sentiment = pd.read_csv(self.processed_dir / sentiment_file)
            # Giả lập cột 'date' cho tin tức (vì mình cào tin trong ngày)
            # Thực tế: Cột này lấy từ 'published_date' của bài báo
            df_sentiment['date'] = pd.to_datetime('today').date() 
            
            # Tính trung bình điểm cảm xúc của tất cả các bài báo trong 1 ngày
            daily_sentiment = df_sentiment.groupby('date')['sentiment_score'].mean().reset_index()
            
            # 3. HỢP NHẤT (Fusion)
            # Lấy bảng Giá làm gốc, đắp điểm Cảm xúc vào theo đúng ngày
            df_merged = pd.merge(df_price, daily_sentiment, left_on='time', right_on='date', how='left')
            
            # Ngày nào không có tin tức -> Cho điểm cảm xúc bằng 0 (Bình thường)
            df_merged['sentiment_score'] = df_merged['sentiment_score'].fillna(0)
            
            logger.info("Đã hợp nhất xong! AI chuẩn bị được nạp đa luồng dữ liệu.")
            return df_merged
            
        except Exception as e:
            logger.error(f"Lỗi khi ghép dữ liệu: {e}")
            return None

    def build_and_train_lstm(self, df: pd.DataFrame):
        """Xây dựng và huấn luyện mạng Nơ-ron nhân tạo LSTM"""
        logger.info("Bắt đầu xây dựng cấu trúc não bộ LSTM...")
        
        # Chọn các cột để AI học (Giá đóng cửa, Khối lượng và CẢM XÚC TIN TỨC)
        features = ['close', 'volume', 'sentiment_score']
        data = df[features].values
        
        # Chuẩn hóa dữ liệu
        scaled_data = self.scaler.fit_transform(data)
        
        # Chế tạo dữ liệu chuỗi (Nhìn 60 ngày trước để đoán ngày mai)
        look_back = 60 
        X, y = [], []
        for i in range(look_back, len(scaled_data)):
            X.append(scaled_data[i-look_back:i]) # Dữ liệu 60 ngày
            y.append(scaled_data[i, 0])          # Giá của ngày hôm sau (cột close)
            
        X, y = np.array(X), np.array(y)
        
        # Cấu trúc mạng Nơ-ron (Bảo có thể show đoạn này khi báo cáo)
        model = Sequential()
        model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
        model.add(Dropout(0.2)) # Chống học vẹt (Overfitting)
        model.add(LSTM(units=50, return_sequences=False))
        model.add(Dropout(0.2))
        model.add(Dense(units=25))
        model.add(Dense(units=1)) # Kết quả xuất ra 1 con số (Dự đoán giá)
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        
        logger.info("Bắt đầu huấn luyện mô hình (Training)... Sẽ mất vài phút!")
        # Cho AI đi học (epochs: số lần lặp lại bài học)
        model.fit(X, y, batch_size=32, epochs=5, verbose=1)
        
        logger.info("🎉 Huấn luyện thành công! Mô hình đã sẵn sàng dự đoán.")
        # Lưu não bộ lại để lần sau không cần huấn luyện lại
        model.save(self.model_dir / "multimodal_lstm.keras")
        return model

if __name__ == "__main__":
    ai_trainer = MultimodalStockPredictor()
    
    # ĐIỀN TÊN FILE CỦA BẠN VÀO ĐÂY (Tên file nằm trong thư mục data/raw và data/processed)
    # Ví dụ:
    PRICE_FILE = "HPG_historical_2026-04-12.csv" 
    SENTIMENT_FILE = "scored_news_2026-04-12.csv"
    
    # 1. Ghép dữ liệu
    df_fused = ai_trainer.merge_features(PRICE_FILE, SENTIMENT_FILE)
    
    if df_fused is not None:
        # 2. Bắt đầu Train AI
        ai_trainer.build_and_train_lstm(df_fused)