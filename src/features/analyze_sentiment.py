import logging
import pandas as pd
from pathlib import Path
from transformers import pipeline
from datetime import datetime

# Cấu hình Logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

class NewsSentimentAnalyzer:
    """
    Class sử dụng PhoBERT để đọc báo và chấm điểm Cảm xúc (Tích cực/Tiêu cực)
    biến văn bản thành con số (Feature Engineering) cho mô hình dự đoán giá.
    """
    def __init__(self, data_dir: str = "../../data"):
        self.raw_dir = Path(data_dir) / "raw"
        self.processed_dir = Path(data_dir) / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Đang tải não bộ AI PhoBERT (Chỉ tải 1 lần duy nhất, vui lòng đợi vài phút)...")
        # Sử dụng mô hình PhoBERT đã được huấn luyện sẵn để phân tích cảm xúc
        self.analyzer = pipeline("sentiment-analysis", model="wonrax/phobert-base-vietnamese-sentiment")
        logger.info("Khởi động AI thành công!")

    def analyze_daily_news(self, date_str: str) -> bool:
        input_file = self.raw_dir / f"vnexpress_news_{date_str}.csv"
        
        if not input_file.exists():
            logger.error(f"Không tìm thấy file tin tức: {input_file}. Hãy chạy file fetch_news.py trước!")
            return False
            
        try:
            df = pd.read_csv(input_file)
            logger.info(f"Đã mở file chứa {len(df)} bài báo. Bắt đầu cho AI đọc và chấm điểm...")
            
            results = []
            for index, row in df.iterrows():
                # Gộp Tiêu đề và Tóm tắt lại để AI có bối cảnh đọc
                text = f"{row['title']}. {row['description']}"
                
                # Cắt ngắn văn bản nếu quá dài (PhoBERT xử lý tốt nhất ở 256 ký tự đầu)
                text = text[:500] 
                
                # Gọi AI dự đoán
                prediction = self.analyzer(text)[0]
                label = prediction['label'] # POS (Tích cực), NEG (Tiêu cực), NEU (Trung lập)
                score = prediction['score'] # Độ tự tin của AI (từ 0 đến 1)
                
                # Chuyển đổi thành điểm số Toán học
                sentiment_score = 0
                if label == 'POS':
                    sentiment_score = score
                elif label == 'NEG':
                    sentiment_score = -score
                    
                results.append({
                    'title': row['title'],
                    'sentiment_label': label,
                    'sentiment_score': round(sentiment_score, 4) # Làm tròn 4 chữ số
                })
                
            # Đóng gói và lưu kết quả ra thư mục processed
            result_df = pd.DataFrame(results)
            output_file = self.processed_dir / f"scored_news_{date_str}.csv"
            result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
            
            logger.info(f"🎉 Hoàn tất! Đã xuất xưởng báo cáo cảm xúc tại: {output_file}")
            
            # In thử 3 dòng đầu cho thầy cô xem demo
            print("\n" + "="*50)
            print("KẾT QUẢ DEMO (3 Bài báo đầu tiên):")
            print(result_df.head(3).to_string())
            print("="*50 + "\n")
            
            return True
            
        except Exception as e:
            logger.error(f"Lỗi hệ thống khi phân tích dữ liệu: {str(e)}")
            return False

if __name__ == "__main__":
    ai_bot = NewsSentimentAnalyzer()
    today = datetime.today().strftime('%Y-%m-%d')
    ai_bot.analyze_daily_news(date_str=today)