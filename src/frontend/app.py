import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# 1. Cấu hình trang Web
st.set_page_config(
    page_title="AI Stock Predictor",
    page_icon="📈",
    layout="wide"
)

# 2. Tiêu đề đồ án
st.title("📈 Hệ thống Dự đoán Chứng khoán Đa phương thức")
st.markdown("""
**Sinh viên thực hiện:** Nguyễn Thái Học  
**Kiến trúc:** Dữ liệu Chuỗi thời gian (Time-series) + Phân tích Cảm xúc Báo chí (NLP PhoBERT) + Mô hình học sâu (LSTM)
---
""")

# 3. Khu vực nhập liệu (Sidebar)
with st.sidebar:
    st.header("⚙️ Bảng Điều Khiển")
    ticker_input = st.text_input("Nhập mã chứng khoán (VD: HPG, FPT):", value="HPG")
    
    # --- ĐOẠN NÀY ĐÃ ĐƯỢC NÂNG CẤP ---
    # st.date_input sẽ hiện ra cái lịch để chọn, mặc định là ngày hôm nay (datetime.now())
    d = st.date_input("Chọn ngày dự đoán:", value=datetime.now())
    
    # Vì Backend API của mình cần chuỗi chữ "YYYY-MM-DD", nên mình phải chuyển cái lịch sang định dạng đó
    date_input = d.strftime('%Y-%m-%d')
    # --------------------------------
    
    predict_btn = st.button("🚀 Bắt đầu Dự đoán", type="primary", use_container_width=True)
# 4. Xử lý khi bấm nút Dự đoán
if predict_btn:
    # Hiển thị vòng xoay đang tải
    with st.spinner('AI đang tổng hợp báo cáo tài chính và đọc tin tức...'):
        try:
            # Gọi xuống cái Backend API FastAPI của bạn
            api_url = f"http://127.0.0.1:8000/predict/{ticker_input.upper()}?date={date_input}"
            response = requests.get(api_url)
            
            if response.status_code == 200:
                data = response.json()
                pred_data = data['prediction']
                history = data['recent_history']
                
                st.success("✅ Khớp lệnh thành công! Báo cáo đã sẵn sàng.")
                
                # --- VẼ GIAO DIỆN KẾT QUẢ ---
                col1, col2, col3 = st.columns(3)
                
                # Thẻ 1: Giá dự đoán
                # Lấy giá trị của ngày cuối cùng trong lịch sử để so sánh
                last_price = history[-1]['price_k'] 
                price_diff = pred_data['predicted_price_k'] - last_price
                
                with col1:
                    st.metric(
                        label=f"Dự đoán Giá mở cửa ngày {date_input}", 
                        value=f"{pred_data['predicted_price_k']:,.0f} VNĐ",
                        # Streamlit sẽ tự bắt dấu âm/dương của price_diff để đổi màu
                        delta=f"{price_diff:,.0f} VNĐ so với phiên trước đó" 
                    )
                
                # Thẻ 2: Điểm cảm xúc báo chí
                sentiment_score = pred_data['market_sentiment_score']
                if sentiment_score > 0:
                    emo_state = "Tích cực 🟢"
                elif sentiment_score < 0:
                    emo_state = "Tiêu cực 🔴"
                else:
                    emo_state = "Trung lập ⚪"
                    
                with col2:
                    st.metric(
                        label="Tâm lý thị trường (PhoBERT AI)", 
                        value=emo_state,
                        # Đưa con số lên đầu để Streamlit nhận diện được dấu trừ (-)
                        delta=f"{sentiment_score:.3f} (Điểm số)" 
                    )
                    
                # Thẻ 3: Thông tin Dev
                with col3:
                    st.info(f"**Developer:** {data['developer']}\n\n**Mã GD:** {data['ticker']}")

                st.markdown("---")
                
                # --- VẼ BIỂU ĐỒ TRỰC QUAN ---
                st.subheader(f"📊 Biểu đồ biến động giá {data['ticker']} (5 ngày gần nhất + Dự đoán)")
                
                # Đưa dữ liệu 5 ngày vào Pandas
                df_hist = pd.DataFrame(history)
                
                # Tạo biểu đồ đường (Line chart) siêu mượt bằng Plotly
                fig = go.Figure()
                
                # Vẽ đường lịch sử thực tế
                fig.add_trace(go.Scatter(
                    x=df_hist['date'], 
                    y=df_hist['price_k'], 
                    mode='lines+markers',
                    name='Giá thực tế',
                    line=dict(color='blue', width=3),
                    marker=dict(size=8)
                ))
                
                # Chèn thêm 1 điểm Dự đoán màu đỏ nối tiếp vào biểu đồ
                last_date = df_hist['date'].iloc[-1]
                fig.add_trace(go.Scatter(
                    x=[last_date, date_input], 
                    y=[df_hist['price_k'].iloc[-1], pred_data['predicted_price_k']], 
                    mode='lines+markers',
                    name='AI Dự đoán',
                    line=dict(color='red', width=3, dash='dash'),
                    marker=dict(size=10, symbol='star')
                ))
                
                st.plotly_chart(fig, use_container_width=True)
# ---           PHẦN RAG LLM MỚI THÊM VÀO ---
                st.markdown("---")
                st.subheader("🤖 Chuyên gia AI Phân tích (RAG)")
                
                # Hiển thị lời giải thích trong một cái hộp đẹp mắt
                st.info(data['explanation'])
                
            else:
                st.error(f"Lỗi từ hệ thống Backend: {response.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("🚨 Không thể kết nối đến Backend API! Bạn đã chạy 'uvicorn main:app' ở cửa sổ Terminal kia chưa?")

else:
    # Màn hình chờ khi chưa bấm nút
    st.info("👈 Nhập mã chứng khoán bên thanh menu và bấm Dự đoán để hệ thống AI hoạt động.")