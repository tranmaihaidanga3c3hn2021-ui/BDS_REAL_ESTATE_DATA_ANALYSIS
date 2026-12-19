
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# PAGE CONFIGURATION
st.set_page_config(
    page_title="BDS Intelligence",
    page_icon="🏙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

st.title("🏙️ BDS INTELLIGENCE")
st.caption("Real Estate Analytics & Price Prediction System")

# LOAD DECISION ENGINE
try:
    from decision_engine import (
        load_model,
        get_model_options,
        analyze_property
    )
except Exception as e:
    st.exception(e)
    st.stop()


@st.cache_data
def load_dataset():
    return pd.read_csv(
        ROOT / "data" / "processed" / "bds_organized.csv"
    )


@st.cache_resource
def load_trained_model():
    return load_model()


try:
    df = load_dataset()
    model, info = load_trained_model()
    options = get_model_options(model)
except Exception as e:
    st.exception(e)
    st.stop()

eda = pd.read_csv(ROOT / "data/cleaned/bds_cleaned.csv", low_memory=False)
market = eda[eda["source"] == "nhatot.com"].copy()

market["price_billion"] = pd.to_numeric(
    market["price_billion"], errors="coerce"
)

market["area_m2"] = pd.to_numeric(
    market["area_m2"], errors="coerce"
)

market = market[
    (market["price_billion"] > 0) &
    (market["area_m2"] > 0)
].copy()

market["price_m2"] = (
    market["price_billion"] * 1000 /
    market["area_m2"]
)

# SIDEBAR
st.sidebar.title("BDS INTELLIGENCE")
st.sidebar.caption("FINAL PROJECT 2026")

page = st.sidebar.radio(
    "CHỨC NĂNG",
    [
        "Tổng quan",
        "Phân tích thị trường",
        "Đánh giá mô hình",
        "Dự đoán & tư vấn"
    ]
)

st.sidebar.divider()
st.sidebar.success(
    f"Model: {info['model_name']}"
)

st.sidebar.write("Python • Machine Learning")
st.sidebar.write("CafeLand • Nhà Tốt")

st.sidebar.caption(
    info.get("data_stage", "")
)

# ==========================================
# PAGE 1 - OVERVIEW
# ==========================================

if page == "Tổng quan":

    st.header("Tổng quan hệ thống")
    st.caption(f"EDA: {len(market):,} tin sau lọc; mô hình: "
               f"{info['training_samples'] + info['testing_samples']:,} tin.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Tổng dữ liệu", f"{len(df):,}")

    c2.metric(
        "Tin rao Nhà Tốt",
        f"{len(df[df['source'] == 'nhatot.com']):,}"
    )

    c3.metric(
        "Dự án CafeLand",
        f"{len(df[df['source'] == 'cafeland.vn']):,}"
    )

    c4.metric(
        "Mô hình được chọn",
        info["model_name"]
    )

    st.divider()

    left, right = st.columns(2)

    sources = (
        df["source"]
        .value_counts()
        .rename_axis("Source")
        .reset_index(name="Count")
    )

    with left:

        fig = px.pie(
            sources,
            names="Source",
            values="Count",
            hole=0.55,
            title="Phân bố nguồn dữ liệu"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        types = (
            market["property_type"]
            .value_counts()
            .rename_axis("Type")
            .reset_index(name="Count")
        )

        fig = px.bar(
            types,
            x="Type",
            y="Count",
            color="Type",
            title="Phân bố loại hình bất động sản"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Data Pipeline")

    st.code(
        "Data Collection\n"
        "      ↓\n"
        "Data Cleaning & EDA\n"
        "      ↓\n"
        "Feature Engineering\n"
        "      ↓\n"
        "Machine Learning\n"
        "      ↓\n"
        "Model Evaluation\n"
        "      ↓\n"
        "Decision Engine\n"
        "      ↓\n"
        "Dashboard & Advisory",
        language="text"
    )

    st.info(
        "Hệ thống sử dụng dữ liệu thực tế "
        "để phân tích thị trường và hỗ trợ "
        "dự đoán giá chào bán bất động sản."
    )

    st.subheader("Dữ liệu mẫu")
    st.dataframe(df.head(20))


# ==========================================
# PAGE 2 - MARKET ANALYTICS
# ==========================================

elif page == "Phân tích thị trường":

    st.header("Phân tích thị trường")
    st.caption(f"Dữ liệu EDA Bài 3: {len(market):,} tin sau lọc.")

    c1, c2 = st.columns(2)

    districts = sorted(
        market["district"].dropna().unique()
    )

    types = sorted(
        market["property_type"].dropna().unique()
    )

    selected_districts = c1.multiselect(
        "Khu vực",
        districts
    )

    selected_types = c2.multiselect(
        "Loại bất động sản",
        types
    )

    filtered = market.copy()

    if selected_districts:
        filtered = filtered[
            filtered["district"].isin(
                selected_districts
            )
        ]

    if selected_types:
        filtered = filtered[
            filtered["property_type"].isin(
                selected_types
            )
        ]

    if filtered.empty:
        st.warning("Không có dữ liệu phù hợp.")
        st.stop()

    a, b, c, d = st.columns(4)

    a.metric("Số tin đăng", f"{len(filtered):,}")

    b.metric(
        "Giá trung bình",
        f"{filtered['price_billion'].mean():.2f} tỷ"
    )

    c.metric(
        "Giá trung vị",
        f"{filtered['price_billion'].median():.2f} tỷ"
    )

    d.metric(
        "Diện tích trung bình",
        f"{filtered['area_m2'].mean():.1f} m²"
    )

    fig = px.histogram(
        filtered,
        x="price_billion",
        nbins=50,
        title="Phân bố giá bất động sản",
        labels={"price_billion": "Giá (tỷ đồng)"}
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        filtered,
        x="area_m2",
        y="price_billion",
        color="property_type",
        title="Mối quan hệ diện tích và giá bán",
        labels={
            "area_m2": "Diện tích (m²)",
            "price_billion": "Giá (tỷ đồng)"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    summary = (
        filtered.groupby("district")["price_m2"]
        .median()
        .reset_index()
        .sort_values("price_m2")
    )

    fig = px.bar(
        summary,
        x="price_m2",
        y="district",
        orientation="h",
        title="Giá trung vị trên m² theo khu vực",
        labels={
            "price_m2": "Triệu đồng/m²",
            "district": "Khu vực"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(filtered)


# ==========================================
# PAGE 3 - MODEL EVALUATION
# ==========================================

elif page == "Đánh giá mô hình":

    st.header("Đánh giá mô hình Machine Learning")

    st.success(
        f"Mô hình được chọn: {info['model_name']}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "MAE",
        f"{info['test_metrics']['MAE']:.4f} tỷ"
    )

    b.metric(
        "RMSE",
        f"{info['test_metrics']['RMSE']:.4f} tỷ"
    )

    c.metric(
        "R²",
        f"{info['test_metrics']['R2']:.4f}"
    )

    path = (
        ROOT / "outputs" / "metrics" /
        "model_comparison_optimized.csv"
    )

    if path.exists():

        comparison = pd.read_csv(path)

        st.subheader("Bảng so sánh mô hình")
        st.dataframe(comparison.round(4))

        metric = st.selectbox(
            "Chỉ số đánh giá",
            [
                "CV_MAE",
                "Test_MAE",
                "Test_RMSE",
                "Test_R2"
            ]
        )

        fig = px.bar(
            comparison,
            x="Model",
            y=metric,
            color="Model",
            text_auto=".4f",
            title=f"So sánh mô hình - {metric}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        fig = px.bar(
            comparison,
            x="Model",
            y=["Train_R2", "Test_R2"],
            barmode="group",
            title="Phân tích Overfitting"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Learning Curve")

    curve = (
        ROOT / "outputs" / "figures" /
        "learning_curve.png"
    )

    if curve.exists():
        st.image(str(curve))

    st.subheader("Thông số mô hình")

    st.json(info["best_params"])

    st.caption(
        "Tiêu chí lựa chọn: MAE thấp nhất "
        "trên 5-Fold Cross-validation."
    )


# ==========================================
# PAGE 4 - PRICE PREDICTION
# ==========================================

elif page == "Dự đoán & tư vấn":

    st.header("Dự đoán giá bất động sản")

    left, right = st.columns(2)

    with left:

        with st.form("prediction_form"):

            district = st.selectbox(
                "Khu vực",
                options["district"]
            )

            property_type = st.selectbox(
                "Loại bất động sản",
                options["property_type"]
            )

            area = st.number_input(
                "Diện tích (m²)",
                min_value=1.0,
                value=50.0
            )

            bedrooms = st.number_input(
                "Số phòng ngủ",
                min_value=0,
                value=2
            )

            toilets = st.number_input(
                "Số phòng vệ sinh",
                min_value=0,
                value=2
            )

            rooms_unknown = st.checkbox(
                "Không có thông tin số phòng"
            )

            legal_status = st.selectbox(
                "Mã tình trạng pháp lý",
                options["legal_status"]
            )

            asking_price = st.number_input(
                "Giá đang rao (tỷ đồng)",
                min_value=0.01,
                value=2.0,
                step=0.1
            )

            submitted = st.form_submit_button(
                "PHÂN TÍCH & DỰ ĐOÁN",
                type="primary"
            )

    with right:

        st.subheader("Kết quả phân tích")

        if submitted:

            features = {
                "area_m2": area,
                "bedrooms": (
                    np.nan if rooms_unknown else bedrooms
                ),
                "toilets": (
                    np.nan if rooms_unknown else toilets
                ),
                "district": district,
                "property_type": property_type,
                "legal_status": legal_status
            }

            try:

                result = analyze_property(
                    model,
                    info,
                    features,
                    asking_price
                )

                predicted = result[
                    "predicted_price_billion"
                ]

                st.metric(
                    "Giá tham chiếu",
                    f"{predicted:.2f} tỷ đồng"
                )

                st.metric(
                    "Giá tham chiếu trên m²",
                    f"{result['predicted_price_per_m2_million']:.2f} triệu"
                )

                st.metric(
                    "Chênh lệch giá rao",
                    f"{result['difference_percent']:.2f}%"
                )

                prices = pd.DataFrame({
                    "Loại giá": [
                        "Giá đang rao",
                        "Giá tham chiếu"
                    ],
                    "Giá": [
                        asking_price,
                        predicted
                    ]
                })

                fig = px.bar(
                    prices,
                    x="Loại giá",
                    y="Giá",
                    color="Loại giá",
                    text_auto=".2f"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.info(result["label"])
                st.write(result["advice"])
                st.warning(result["warning"])
                st.caption(result["disclaimer"])

            except Exception as e:

                st.exception(e)

        else:

            st.info(
                "Nhập thông tin bất động sản "
                "và nhấn nút phân tích."
            )

    st.caption(
        "Các mã pháp lý được giữ nguyên theo dữ liệu nguồn. "
        "Kết quả không thay thế thẩm định giá chuyên nghiệp."
    )

# FOOTER
st.divider()

st.caption(
    "BDS INTELLIGENCE | FINAL PROJECT 2026 | "
    "DATA ANALYSIS PROGRAMMING"
)
