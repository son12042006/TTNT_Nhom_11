# House Price Prediction - Streamlit Demo

## 1. Yêu cầu
- Python 3.10 trở lên (khuyến nghị Python 3.11/3.12)
- Kết nối Internet ở lần đầu cài thư viện

## 2. Cài đặt
Mở Terminal/CMD tại thư mục dự án:

*Kiểm tra phiên bản py
```bash
py -0
```

Cài môi trường (nếu có 2 môi trường thì thêm số phiên bản sau python)
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Cài thư viện:
```bash
pip install -r requirements.txt
```

## 3. Huấn luyện mô hình
```bash
python train_model.py
```
Lệnh này tạo `house_price_models.pkl`.

## 4. Chạy ứng dụng
```bash
streamlit run app.py
```
Mở địa chỉ hiển thị trong Terminal: http://localhost:8501.


