from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from joblib import load

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "housing_dataset.csv"
MODEL_PATH = BASE_DIR / "house_price_models.pkl"

st.set_page_config(page_title="Dự đoán giá nhà", page_icon="🏠", layout="wide")

st.markdown("""
<style>
    .main {background-color: #f7f9fc;}
    div[data-testid="stMetric"] {
        background: white; padding: 16px; border-radius: 12px;
        border: 1px solid #e7ebf2;
    }
    .block-container {padding-top: 1.5rem;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    return load(MODEL_PATH)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

def prepare_input(area, floors, bedrooms, distance, road, school, age, elevator, legal):
    row = pd.DataFrame([{
        "Area": area, "Floors": floors, "Bedrooms": bedrooms,
        "Distance_Center_km": distance, "Road_Width_m": road,
        "School_Score": school, "House_Age": age,
        "Elevator": elevator, "Legal_Document": legal
    }])
    row["TotalArea_Est"] = row["Area"] * row["Floors"]
    row["CenterProximity"] = 1 / (row["Distance_Center_km"] + 1)
    row["Area_x_Road"] = row["Area"] * row["Road_Width_m"]
    return row

st.title("🏠 DỰ ĐOÁN GIÁ NHÀ BẰNG MÔ HÌNH HỒI QUY")
st.caption("Ứng dụng học máy minh họa – dữ liệu mô phỏng phục vụ học tập")

if not MODEL_PATH.exists():
    st.error("Chưa tìm thấy house_price_models.pkl. Hãy chạy lệnh: python train_model.py")
    st.stop()
if not DATA_PATH.exists():
    st.error("Không tìm thấy housing_dataset.csv trong thư mục dự án.")
    st.stop()

artifacts = load_artifacts()
data = load_dataset()
models = artifacts["models"]
metrics = artifacts["metrics"]

st.sidebar.header("🔧 Thông số bất động sản")
st.sidebar.caption("Điều chỉnh thông số để xem kết quả dự đoán")
area = st.sidebar.slider("Diện tích (m²)", 35.0, 220.0, 85.0, 1.0)
floors = st.sidebar.slider("Số tầng", 1, 6, 4)
bedrooms = st.sidebar.slider("Số phòng ngủ", 1, 6, 3)
distance = st.sidebar.slider("Khoảng cách trung tâm (km)", 0.5, 18.0, 4.5, 0.5)
road = st.sidebar.slider("Bề rộng đường (m)", 2.0, 16.0, 7.5, 0.5)
school = st.sidebar.slider("Điểm trường học", 3.0, 10.0, 8.0, 0.5)
age = st.sidebar.slider("Tuổi nhà (năm)", 0, 35, 5)
elevator = st.sidebar.checkbox("Có thang máy", value=True)
legal = st.sidebar.checkbox("Có sổ đỏ", value=True)
selected_model = st.sidebar.selectbox("Mô hình hồi quy", list(models.keys()), index=4)

input_df = prepare_input(area, floors, bedrooms, distance, road, school, age,
                         int(elevator), int(legal))
selected_prediction = float(models[selected_model].predict(input_df)[0])
all_predictions = {
    name: float(model.predict(input_df)[0]) for name, model in models.items()
}
rmse = metrics[selected_model]["RMSE"]
lower = max(0, selected_prediction - rmse)
upper = selected_prediction + rmse
unit_price = selected_prediction * 1_000_000_000 / area

tab1, tab2, tab3 = st.tabs([
    "💰 Định giá trực tiếp", "📊 So sánh mô hình", "🗂️ Khám phá dữ liệu"
])
    
with tab1:
    st.subheader("Kết quả định giá bất động sản")
    st.write(f"Mô hình đang sử dụng: **{selected_model}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Giá nhà dự đoán", f"{selected_prediction:.3f} tỷ VNĐ")
    c2.metric("Đơn giá trung bình", f"{unit_price/1e6:,.1f} triệu VNĐ/m²")
    c3.metric("Khoảng tham khảo (± RMSE)", f"{lower:.2f} – {upper:.2f} tỷ")

    st.info("Khoảng tham khảo được tính bằng dự đoán ± RMSE trên tập kiểm tra; đây không phải khoảng tin cậy thống kê.")

    st.markdown("#### So sánh giá dự đoán của 5 mô hình")

    chart_df = pd.DataFrame({
        "Mô hình": list(all_predictions.keys()),
        "Giá dự đoán (tỷ VNĐ)": list(all_predictions.values())
    }).set_index("Mô hình")

    fig, ax = plt.subplots(figsize=(12, 5))

    labels = list(chart_df.index)
    values = chart_df.iloc[:, 0].values
    x = np.arange(len(labels))

    bars = ax.bar(x, values, color="royalblue", width=0.7)

# Hiển thị giá trị trên đầu mỗi cột
    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4,
        fontsize=10,
        fontweight="bold"
    )
    ax.set_ylim(0, max(values) * 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=10)
    ax.set_title("So sánh giá dự đoán của 5 mô hình")
    ax.set_xlabel("Mô hình")
    ax.set_ylabel("Giá dự đoán (tỷ VNĐ)")

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    with st.expander("Xem thông số đầu vào đã xử lý"):
        st.dataframe(input_df, use_container_width=True)


with tab2:
    st.subheader("Đánh giá hiệu năng các mô hình")
    metric_df = pd.DataFrame(metrics).T
    metric_df.index.name = "Mô hình"
    st.dataframe(metric_df.style.format("{:.4f}"), use_container_width=True)
    st.caption("MAE, MSE, RMSE càng thấp càng tốt; R² càng gần 1 càng tốt.")
    st.markdown("#### Phân tích độ nhạy theo diện tích")
    areas = np.arange(40, 201, 5)
    sensitivity = []
    for a in areas:
        sample = prepare_input(a, floors, bedrooms, distance, road, school, age,
                               int(elevator), int(legal))
        sensitivity.append({
            "Diện tích (m²)": a,
            "Linear Regression": float(models["Linear Regression"].predict(sample)[0]),
            "Gradient Boosting": float(models["Gradient Boosting"].predict(sample)[0])
        })
    sens_df = pd.DataFrame(sensitivity).set_index("Diện tích (m²)")
    st.line_chart(sens_df)
    st.caption("Các thông số khác được giữ cố định theo lựa chọn ở thanh Sidebar.")

with tab3:
    st.subheader("Tổng quan bộ dữ liệu bất động sản")
    a, b, c = st.columns(3)
    a.metric("Số bản ghi", f"{len(data):,}")
    b.metric("Số thuộc tính", len(data.columns)-1)
    c.metric("Giá trung bình", f"{data['Price_Billion'].mean():.2f} tỷ VNĐ")
    st.markdown("#### Thống kê mô tả")
    st.dataframe(data.describe().T, use_container_width=True)
    st.markdown("#### 20 bản ghi đầu tiên")
    st.dataframe(data.head(20), use_container_width=True)
    st.markdown("#### Phân phối giá nhà")
    hist = data[["Price_Billion"]]
    

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.hist(
        data["Price_Billion"],
        bins=20,
        color="royalblue",
        edgecolor="white",
        alpha=0.9
    )

    ax.set_title("Phân phối giá nhà")
    ax.set_xlabel("Giá nhà (tỷ VNĐ)")
    ax.set_ylabel("Số lượng bất động sản")

    ax.tick_params(axis="x", labelrotation=0)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


st.divider()
