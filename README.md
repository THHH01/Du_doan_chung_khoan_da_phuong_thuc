# 📈 AI Stock Predictor - Dự án Suri Cần Thơ 🚀

**Hệ thống Dự đoán Chứng khoán Đa phương thức dựa trên Học sâu (LSTM) và Xử lý Ngôn ngữ Tự nhiên (RAG)**

Dự án là một giải pháp Backend toàn diện, kết hợp giữa việc phân tích số liệu lịch sử giá (Time-series) và phân tích tâm lý báo chí (Sentiment Analysis) để đưa ra dự báo giá cổ phiếu minh bạch và trực quan.

## 🌟 Điểm nổi bật của kiến trúc (Core Features)

* **Kiến trúc Đa phương thức (Multimodal):** Kết hợp mô hình kỹ thuật (LSTM) và mô hình ngôn ngữ (PhoBERT + Gemini AI) hoạt động song song.
* **Chuyên gia AI Giải thích (RAG System):** Sử dụng LLM để đọc hiểu các mâu thuẫn giữa tin tức và giá (hiện tượng "Tin ra là bán"), từ đó đưa ra lời khuyên đầu tư sắc bén.
* **Cơ chế Chống sập (Auto-Fallback):** Tự động luân chuyển model AI (từ Gemini 2.5 Flash sang 1.5 Pro) khi API gặp lỗi kẹt xe (503) hoặc hết Quota (429), đảm bảo hệ thống luôn hoạt động (High Availability).
* **Backtesting Chuẩn xác:** Loại bỏ hoàn toàn rủi ro Rò rỉ dữ liệu (Data Leakage) bằng cơ chế Global Scaling trên tập 150 ngày và giới hạn cửa sổ thời gian, giúp AI phân tích quá khứ chính xác 100%.
* **Tự động hóa luồng dữ liệu:** Tự động gọi API kéo giá (vnstock) và kích hoạt Bot cào tin tức tài chính theo thời gian thực nếu dữ liệu bị thiếu.
* **Giao diện Động (Dynamic UI):** Các chỉ báo tự động tính toán và thay đổi (Tăng/Giảm, Xanh/Đỏ) dựa trên mốc giá tham chiếu của phiên trước đó.

## 🛠️ Công nghệ Sử dụng (Tech Stack)

* **Backend & API:** FastAPI, Python, Uvicorn.
* **Frontend:** Streamlit, Plotly (Biểu đồ tương tác).
* **Machine Learning:** TensorFlow/Keras (LSTM), Scikit-learn, Pandas, NumPy.
* **Generative AI & NLP:** Google GenAI SDK, PhoBERT.
* **Data Scraping:** Vnstock, BeautifulSoup4.

## 🚀 Hướng dẫn Cài đặt & Khởi chạy

### Bước 1: Cài đặt thư viện
Yêu cầu Python 3.9+. Mở Terminal và chạy lệnh sau:
pip install fastapi uvicorn streamlit pandas numpy tensorflow scikit-learn vnstock plotly google-genai beautifulsoup4

### Bước 2: Cấu hình hệ thống
Mở file src/api/main.py. Tìm đến phần khai báo API_KEY và thay bằng mã Google Gemini API Key của bạn để kích hoạt hệ thống RAG:
API_KEY = "NHẬP_API_KEY_CỦA_BẠN_VÀO_ĐÂY"

### Bước 3: Khởi chạy dịch vụ
Hệ thống yêu cầu chạy song song 2 dịch vụ. Hãy mở 2 cửa sổ Terminal:

1. Khởi động Backend (API Server):
cd src/api
python -m uvicorn main:app --reload
(Server sẽ chạy tại: http://127.0.0.1:8000)

2. Khởi động Frontend (Giao diện Web):
streamlit run app.py
(Giao diện sẽ hiển thị tại: http://localhost:8501)
