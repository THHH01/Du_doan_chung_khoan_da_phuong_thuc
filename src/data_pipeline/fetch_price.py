import logging
import pandas as pd
from pathlib import Path
# Cập nhật: Cách gọi thư viện mới nhất của vnstock
from vnstock import Vnstock
from datetime import datetime

# 1. Cấu hình hệ thống Ghi nhật ký (Logging)
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

class StockDataCollector:
    """
    Class chuyên đảm nhiệm việc thu thập và lưu trữ dữ liệu lịch sử giá chứng khoán.
    (Đã cập nhật theo core Vnstock3)
    """
    def __init__(self, data_dir: str = "../../data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True) 

    def fetch_historical_price(self, ticker: str, start_date: str, end_date: str) -> bool:
        logger.info(f"Bắt đầu tải dữ liệu mã chứng khoán: {ticker} từ {start_date} đến {end_date}")
        
        try:
            # 2. Áp dụng chuẩn API mới của Vnstock
            # Khởi tạo đối tượng chứng khoán, dùng nguồn dữ liệu từ VCI (Bản Việt)
            stock = Vnstock().stock(symbol=ticker, source='VCI')
            
            # Lấy dữ liệu lịch sử giá
            df = stock.quote.history(start=start_date, end=end_date)
            
            if df is None or df.empty:
                logger.warning(f"Không có dữ liệu cho mã {ticker}. Hãy kiểm tra lại thông tin.")
                return False
                
            file_path = self.data_dir / f"{ticker}_historical_{end_date}.csv"
            
            df.to_csv(file_path, index=False)
            logger.info(f"Đã lưu dữ liệu thành công tại: {file_path}")
            logger.info(f"Kích thước dữ liệu: {df.shape[0]} dòng, {df.shape[1]} cột.")
            
            return True
            
        except Exception as e:
            logger.error(f"Lỗi hệ thống khi tải dữ liệu mã {ticker}: {str(e)}")
            return False

if __name__ == "__main__":
    collector = StockDataCollector()
    
    today = datetime.today().strftime('%Y-%m-%d')
    # Chạy thử với mã HPG (Hòa Phát)
    collector.fetch_historical_price(ticker="HPG", start_date="2022-01-01", end_date=today)