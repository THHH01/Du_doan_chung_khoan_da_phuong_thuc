import logging
import requests
import pandas as pd
from bs4 import BeautifulSoup
from pathlib import Path
from datetime import datetime

# Cấu hình Logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - [%(levelname)s] - %(message)s'
)
logger = logging.getLogger(__name__)

class NewsDataCollector:
    """
    Class chuyên thu thập tin tức kinh tế/doanh nghiệp từ VnExpress
    để làm dữ liệu đầu vào cho hệ thống RAG phân tích cảm xúc.
    """
    def __init__(self, data_dir: str = "../../data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Đóng giả trình duyệt để báo không chặn
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }

    def fetch_vnexpress_rss(self) -> bool:
        """
        Cào dữ liệu từ luồng RSS Kinh Doanh của VnExpress.
        """
        # Đường dẫn RSS chính thức và cực kỳ ổn định của VnExpress
        url = "https://vnexpress.net/rss/kinh-doanh.rss"
        logger.info(f"Đang thả bot cào tin tức tại VnExpress: {url}")
        
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            response.raise_for_status() 
            
            # Đọc hiểu cấu trúc XML
            soup = BeautifulSoup(response.content, 'xml')
            
            # Tìm thẻ chứa bài viết
            articles = soup.find_all('item')
            news_list = []
            
            for item in articles:
                news_list.append({
                    'title': item.title.text if item.title else '',
                    'description': item.description.text.split('</br>')[-1].strip() if item.description else '', # Lấy phần tóm tắt tin
                    'link': item.link.text if item.link else '',
                    'published_date': item.pubDate.text if item.pubDate else ''
                })
                
            if not news_list:
                logger.warning("Không tìm thấy bài báo nào!")
                return False
                
            # Đóng gói và xuất file
            df = pd.DataFrame(news_list)
            
            today = datetime.today().strftime('%Y-%m-%d')
            file_path = self.data_dir / f"vnexpress_news_{today}.csv"
            
            df.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            logger.info(f"Đã lưu thành công {len(df)} bài báo mới nhất vào: {file_path}")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Lỗi kết nối mạng: {str(e)}")
            return False
        except Exception as e:
            logger.error(f"Lỗi không xác định: {str(e)}")
            return False

if __name__ == "__main__":
    scraper = NewsDataCollector()
    scraper.fetch_vnexpress_rss()