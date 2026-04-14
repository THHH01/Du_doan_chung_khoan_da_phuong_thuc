import os
import sys

# Chỉ đường cho Python tìm thấy thư mục database
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(parent_dir)

# Import thư viện THEO CHUẨN MỚI NHẤT CỦA GOOGLE
from google import genai
import logging
from database.db_manager import DatabaseManager

# Cấu hình Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(__name__)

class RAGExplainer:
    """
    Hệ thống RAG: Truy xuất tin tức từ MySQL và dùng LLM để giải thích dự đoán.
    (Đã nâng cấp lên SDK google-genai mới nhất)
    """
    def __init__(self, api_key: str):
        # Khởi tạo Client AI theo kiến trúc mới
        self.client = genai.Client(api_key=api_key)
        self.db = DatabaseManager()

    def get_explanation(self, ticker: str, predicted_price: float, sentiment_score: float):
        logger.info(f"Đang thực hiện quy trình RAG cho mã {ticker}...")
        
        # 1. RETRIEVAL: Lấy 5 tin tức nóng nhất từ MySQL
        query = f"""
            SELECT title FROM news_sentiment 
            ORDER BY ABS(sentiment_score) DESC 
            LIMIT 5
        """
        news_df = self.db.query_data(query)
        news_titles = news_df['title'].tolist() if not news_df.empty else ["Không có tin tức đặc biệt"]
        context = "\n- ".join(news_titles)

        # 2. AUGMENTATION & GENERATION
        prompt = f"""
        Bạn là một chuyên gia phân tích chứng khoán cao cấp. 
        Dựa trên dữ liệu sau:
        - Mã cổ phiếu: {ticker}
        - Giá dự đoán ngày mai: {predicted_price} (nghìn đồng)
        - Điểm cảm xúc thị trường (từ -1 đến 1): {sentiment_score}
        - Các tin tức nổi bật trong ngày:
        {context}

        Hãy viết một đoạn phân tích ngắn gọn (khoảng 3-4 câu) giải thích lý do tại sao giá lại có xu hướng như vậy. 
        Yêu cầu: Giọng văn chuyên nghiệp, đi thẳng vào vấn đề, phân tích sự liên quan giữa tin tức và giá.
        """

        try:
            # Lần thử 1: Gọi model 2.5 xịn nhất
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            return response.text
            
        except Exception as e:
            error_msg = str(e)
            
            # KIỂM TRA: Nếu là lỗi kẹt xe (503) hoặc hết quota (429) -> Kích hoạt Fallback
            if "503" in error_msg or "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg:
                logger.warning("⚠️ Làn 2.5 đang kẹt xe! Hệ thống tự động chuyển sang làn 1.5-flash...")
                try:
                    # Lần thử 2: Chuyển sang model 1.5 siêu ổn định
                    response = self.client.models.generate_content(
                        model='gemini-1.5-pro',
                        contents=prompt
                    )
                    return response.text
                except Exception as e_fallback:
                    # Nếu cả 2 làn đều sập (cực kỳ hiếm)
                    logger.error(f"❌ Lỗi khi gọi LLM (cả 2 làn đều sập): {e_fallback}")
                    return "🤖 AI: 'Hệ thống ngôn ngữ đang bảo trì, vui lòng thử lại sau.'"
            else:
                # Nếu là lỗi khác (như sai API Key, mất mạng...)
                logger.error(f"❌ Lỗi khi gọi LLM (Lỗi hệ thống): {e}")
                return "🤖 AI: 'Hệ thống ngôn ngữ đang bảo trì, vui lòng thử lại sau.'"

if __name__ == "__main__":
    # BẢO HÃY DÁN LẠI CÁI API KEY (CỦA DỰ ÁN PHẬT GIÁO) VÀO ĐÂY NHÉ:
    YOUR_API_KEY = ""
    
    explainer = RAGExplainer(api_key=YOUR_API_KEY)
    print("\n--- KẾT QUẢ AI LẬP LUẬN ---")
    print(explainer.get_explanation("HPG", 30.0, -0.15))
    print("----------------------------\n")