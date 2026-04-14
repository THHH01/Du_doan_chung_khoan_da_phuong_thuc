import logging
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError

# Cấu hình Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Class chuyên xử lý mọi giao tiếp với MySQL. 
    Sử dụng SQLAlchemy để tự động map dữ liệu từ Pandas thẳng vào Database.
    """
    def __init__(self, host='localhost', user='root', password='', database='stock_predictor_db'):
        # Tạo chuỗi kết nối (Connection String)
        # Nếu MySQL của bạn có mật khẩu thì điền vào chỗ password=''
        self.connection_string = f"mysql+mysqlconnector://{user}:{password}@{host}/{database}"
        self.engine = create_engine(self.connection_string)
        
    def save_dataframe_to_sql(self, df: pd.DataFrame, table_name: str, if_exists: str = 'append'):
        """
        Lưu nguyên một bảng dữ liệu vào MySQL chỉ bằng 1 dòng code.
        Nếu bảng chưa có, tự động tạo bảng. Nếu có rồi, chèn thêm dữ liệu vào cuối (append).
        """
        try:
            logger.info(f"Đang đẩy dữ liệu vào bảng '{table_name}' trong MySQL...")
            # Phép thuật của Pandas + SQLAlchemy nằm ở dòng này:
            df.to_sql(name=table_name, con=self.engine, if_exists=if_exists, index=False)
            logger.info(f"✅ Đã lưu thành công {len(df)} dòng vào bảng '{table_name}'.")
            return True
        except SQLAlchemyError as e:
            logger.error(f"❌ Lỗi khi lưu vào MySQL: {e}")
            return False

    def query_data(self, sql_query: str) -> pd.DataFrame:
        """
        Hàm này lát nữa con AI RAG sẽ dùng để tìm kiếm tin tức giải thích cho người dùng.
        Nó nhận vào câu lệnh SQL và trả về một bảng dữ liệu.
        """
        try:
            df = pd.read_sql(sql_query, con=self.engine)
            return df
        except SQLAlchemyError as e:
            logger.error(f"❌ Lỗi khi truy vấn MySQL: {e}")
            return pd.DataFrame()

# ==========================================
# TEST THỬ CHỨC NĂNG (Dành cho việc di chuyển data cũ)
# ==========================================
if __name__ == "__main__":
    db = DatabaseManager()
    
    # Giả sử chúng ta đọc cái file CSV tin tức lúc nãy
    try:
        # Nhớ đổi đường dẫn/tên file cho đúng với file đang có trong máy bạn
        sample_news_file = "../../data/processed/scored_news_2026-04-12.csv"
        df_news = pd.read_csv(sample_news_file)
        
        # Thêm cột ticker (mã chứng khoán) để lát AI dễ tìm
        df_news['ticker'] = 'MARKET_GENERAL' 
        
        # Đẩy thẳng vào MySQL
        db.save_dataframe_to_sql(df_news, table_name='news_sentiment')
        
        print("\n🔍 Đang test thử truy vấn (Dành cho AI RAG):")
        # Tìm những bài báo có tin tức XẤU (điểm < 0)
        query = "SELECT title, sentiment_score FROM news_sentiment WHERE sentiment_score < 0 LIMIT 3"
        result = db.query_data(query)
        print(result)
        
    except FileNotFoundError:
        print("Không tìm thấy file CSV để test. Nhưng class Database đã sẵn sàng!")