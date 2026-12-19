
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="BDS Intelligence PRO",
    page_icon="🏙️",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "outputs" / "metrics"
FIGURES = ROOT / "outputs" / "figures"

sys.path.insert(0, str(ROOT / "src"))

from decision_engine import (
    load_model,
    get_model_options,
    analyze_property
)

from preprocessing import load_data

# ==========================================
# DESIGN SYSTEM
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1600px;
}
[data-testid="stSidebar"] {
    background: #0d1b2d;
}
[data-testid="stMetric"] {
    background: rgba(100,140,190,0.09);
    border: 1px solid rgba(100,160,220,0.22);
    padding: 18px;
    border-radius: 14px;
}
div.stButton > button,
div.stFormSubmitButton > button {
    border-radius: 10px;
    font-weight: 700;
}
.hero {
    background: linear-gradient(110deg,#122b49,#124e69);
    border: 1px solid #246080;
    padding: 24px;
    border-radius: 18px;
    margin-bottom: 25px;
    color: white;
}
.hero h1 {
    color: white;
    margin: 0;
    font-size: 32px;
}
.hero p {
    color: #b9d8ec;
    margin-bottom: 0;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# DATA & MODEL
# ==========================================

@st.cache_data
def get_data():
    raw = pd.read_csv(
        ROOT / "data" / "processed" /
        "bds_organized.csv"
    )

    model_data = load_data()
    eda = pd.read_csv(ROOT / "data/cleaned/bds_cleaned.csv", low_memory=False)
    market = eda[eda["source"] == "nhatot.com"].copy()

    market["price_m2"] = (
        market["price_billion"] * 1000 /
        market["area_m2"]
    )

    return raw, market, len(model_data)


@st.cache_resource
def get_model():
    return load_model()


try:
    raw, market, model_count = get_data()
    model, info = get_model()
    options = get_model_options(model)
except Exception as e:
    st.exception(e)
    st.stop()


def chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=65, b=20),
        font=dict(size=13),
        colorway=[
            "#38BDF8",
            "#818CF8",
            "#34D399",
            "#FBBF24",
            "#FB7185"
        ]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def read_metrics(filename):
    path = METRICS / filename

    if path.exists():
        return pd.read_csv(path)

    return None


def export_csv(data, filename):
    st.download_button(
        "⬇ Xuất dữ liệu CSV",
        data.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv"
    )


comparison = read_metrics(
    "model_comparison_optimized.csv"
)

regularization = read_metrics(
    "regularization_metrics.csv"
)

if regularization is not None:
    comparison = pd.concat(
        [comparison, regularization],
        ignore_index=True
    )

if comparison is not None:
    comparison = comparison.sort_values("CV_MAE")


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.markdown("# 🏙️ BDS PRO")
st.sidebar.caption("SMART REAL ESTATE PLATFORM")
st.sidebar.divider()

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "◈ Tổng quan",
        "▥ Phân tích thị trường",
        "◎ Đánh giá mô hình",
        "◇ Dự đoán & tư vấn",
        "⌕ Tìm kiếm bất động sản",
        "⇄ So sánh bất động sản"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    f"ML Engine: {info['model_name']}"
)

st.sidebar.metric(
    "CV MAE",
    f"{info['cv_mae']:.4f} tỷ"
)

st.sidebar.caption("Python • Streamlit • Machine Learning")
st.sidebar.caption(info.get("data_stage", ""))

st.markdown("""
<div class="hero">
<h1>🏙️ BDS INTELLIGENCE PRO</h1>
<p>REAL ESTATE ANALYTICS • MACHINE LEARNING • DECISION SUPPORT</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# PAGE 1 - OVERVIEW
# ==========================================

if page == "◈ Tổng quan":

    st.header("Market Intelligence")

    c = st.columns(5)

    c[0].metric("Tổng bản ghi", f"{len(raw):,}")
    c[1].metric("Mẫu mô hình", f"{model_count:,}")
    c[2].metric(
        "Dự án CafeLand",
        f"{(raw['source'] == 'cafeland.vn').sum():,}"
    )
    c[3].metric(
        "Khu vực EDA",
        market["district"].nunique()
    )
    c[4].metric(
        "ML Models",
        len(comparison) if comparison is not None else 3
    )

    st.caption(f"Phân tích thị trường Bài 3: {len(market):,} tin sau lọc. "
               f"Mô hình Bài 4: {model_count:,} tin trước lọc giá và điền thiếu.")

    left, right = st.columns(2)

    with left:
        counts = (
            raw["source"].value_counts()
            .rename_axis("Source")
            .reset_index(name="Count")
        )

        chart(px.pie(
            counts,
            names="Source",
            values="Count",
            hole=0.65,
            title="Phân bố nguồn dữ liệu"
        ))

    with right:
        counts = (
            market["property_type"].value_counts()
            .rename_axis("Type")
            .reset_index(name="Count")
        )

        chart(px.bar(
            counts,
            x="Type",
            y="Count",
            color="Type",
            title="Cơ cấu loại hình bất động sản"
        ))

    if comparison is not None:

        chart(px.bar(
            comparison,
            x="Model",
            y=["CV_MAE", "Test_MAE"],
            barmode="group",
            title="Hiệu quả các mô hình Machine Learning"
        ))

    st.subheader("Kiến trúc hệ thống")

    st.code(
        "CafeLand + Nha Tot\n"
        "        |\n"
        "Data Cleaning & EDA\n"
        "        |\n"
        "Feature Engineering\n"
        "        |\n"
        "Machine Learning Pipeline\n"
        "        |\n"
        "Cross-validation & Optimization\n"
        "        |\n"
        "Decision Engine\n"
        "        |\n"
        "Dashboard & Advisory",
        language="text"
    )

    st.info(
        "Mô hình hồi quy chỉ sử dụng tin rao Nhà Tốt. "
        "Dữ liệu dự án CafeLand dùng cho tổng quan nguồn dữ liệu, "
        "không sử dụng giá ước tính giả định để huấn luyện."
    )


# ==========================================
# PAGE 2 - MARKET ANALYTICS
# ==========================================

elif page == "▥ Phân tích thị trường":

    st.header("Market Analytics")
    st.caption(f"Dữ liệu EDA Bài 3: {len(market):,} tin sau lọc.")

    a, b, c = st.columns(3)

    districts = a.multiselect(
        "Khu vực",
        options["district"]
    )

    types = b.multiselect(
        "Loại bất động sản",
        options["property_type"]
    )

    max_price = float(market["price_billion"].max())

    price_range = c.slider(
        "Khoảng giá (tỷ đồng)",
        0.0,
        max_price,
        (0.0, max_price)
    )

    filtered = market[
        market["price_billion"].between(*price_range)
    ].copy()

    if districts:
        filtered = filtered[
            filtered["district"].isin(districts)
        ]

    if types:
        filtered = filtered[
            filtered["property_type"].isin(types)
        ]

    if filtered.empty:
        st.warning("Không có dữ liệu phù hợp.")
        st.stop()

    c = st.columns(4)

    c[0].metric("Tin đăng", len(filtered))
    c[1].metric(
        "Giá trung bình",
        f"{filtered['price_billion'].mean():.2f} tỷ"
    )
    c[2].metric(
        "Giá trung vị",
        f"{filtered['price_billion'].median():.2f} tỷ"
    )
    c[3].metric(
        "Giá/m² trung vị",
        f"{filtered['price_m2'].median():.1f} triệu"
    )

    left, right = st.columns(2)

    with left:
        chart(px.histogram(
            filtered,
            x="price_billion",
            nbins=40,
            title="Phân bố giá chào bán",
            labels={"price_billion": "Tỷ đồng"}
        ))

    with right:
        chart(px.scatter(
            filtered,
            x="area_m2",
            y="price_billion",
            color="property_type",
            title="Diện tích và giá chào bán",
            hover_data=["district"],
            labels={
                "area_m2": "Diện tích (m²)",
                "price_billion": "Giá (tỷ đồng)"
            }
        ))

    summary = (
        filtered.groupby("district")
        .agg(
            Median_Price=("price_m2", "median"),
            Listings=("price_m2", "size")
        )
        .reset_index()
        .sort_values("Median_Price")
    )

    chart(px.bar(
        summary,
        x="Median_Price",
        y="district",
        orientation="h",
        color="Median_Price",
        hover_data=["Listings"],
        title="Giá/m² trung vị theo khu vực"
    ))

    st.dataframe(filtered, hide_index=True)
    export_csv(filtered, "market_analysis.csv")


# ==========================================
# PAGE 3 - MACHINE LEARNING
# ==========================================

elif page == "◎ Đánh giá mô hình":

    st.header("Machine Learning Intelligence")

    c = st.columns(4)

    c[0].metric("Selected Model", info["model_name"])
    c[1].metric(
        "Test MAE",
        f"{info['test_metrics']['MAE']:.4f}"
    )
    c[2].metric(
        "Test RMSE",
        f"{info['test_metrics']['RMSE']:.4f}"
    )
    c[3].metric(
        "Test R²",
        f"{info['test_metrics']['R2']:.4f}"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Model Comparison",
        "Feature Importance",
        "Residual Analysis",
        "Learning Curve & VIF"
    ])

    with tab1:

        if comparison is not None:

            st.dataframe(
                comparison.round(4),
                hide_index=True
            )

            metric = st.selectbox(
                "Chỉ số đánh giá",
                [
                    "CV_MAE",
                    "Test_MAE",
                    "Test_RMSE",
                    "Test_R2"
                ]
            )

            chart(px.bar(
                comparison,
                x="Model",
                y=metric,
                color="Model",
                text_auto=".4f",
                title=f"Model Comparison: {metric}"
            ))

            chart(px.bar(
                comparison,
                x="Model",
                y=["Train_R2", "Test_R2"],
                barmode="group",
                title="Train/Test Performance"
            ))

        st.json(info["best_params"])

        st.caption(
            "Mô hình triển khai được lựa chọn theo "
            "CV MAE tại STEP 08."
        )

    with tab2:

        estimator = model.named_steps["regressor"]

        if hasattr(estimator, "feature_importances_"):

            names = (
                model.named_steps["preprocessor"]
                .get_feature_names_out()
            )

            importance = pd.DataFrame({
                "Feature": names,
                "Importance": estimator.feature_importances_
            })

            importance = (
                importance.nlargest(15, "Importance")
                .sort_values("Importance")
            )

            chart(px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                color="Importance",
                title="Top 15 đặc trưng của mô hình triển khai"
            ))

            st.caption(
                "Feature Importance không chứng minh "
                "quan hệ nhân quả."
            )

        else:
            st.info("Mô hình không hỗ trợ Feature Importance dạng cây.")

    with tab3:

        pred = read_metrics(
            "best_model_predictions.csv"
        )

        if pred is not None:

            fig = px.scatter(
                pred,
                x="Actual_Price",
                y="Predicted_Price",
                title="Actual vs Predicted"
            )

            low = min(
                pred["Actual_Price"].min(),
                pred["Predicted_Price"].min()
            )

            high = max(
                pred["Actual_Price"].max(),
                pred["Predicted_Price"].max()
            )

            fig.add_shape(
                type="line",
                x0=low, y0=low,
                x1=high, y1=high,
                line=dict(
                    color="#FBBF24",
                    dash="dash"
                )
            )

            chart(fig)

            fig = px.scatter(
                pred,
                x="Predicted_Price",
                y="Residual",
                title="Residual Analysis"
            )

            fig.add_hline(y=0, line_dash="dash")
            chart(fig)

            chart(px.histogram(
                pred,
                x="Residual",
                nbins=40,
                title="Phân bố sai số dự đoán"
            ))

    with tab4:

        curve = read_metrics("learning_curve.csv")

        if curve is not None:
            chart(px.line(
                curve,
                x="Training_Samples",
                y=["Train_MAE", "Validation_MAE"],
                markers=True,
                title="Learning Curve"
            ))

        corr_path = METRICS / "numerical_correlation.csv"

        if corr_path.exists():
            corr = pd.read_csv(corr_path, index_col=0)

            chart(px.imshow(
                corr,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
                title="Ma trận tương quan trên tập Train"
            ))

        vif = read_metrics("vif_metrics.csv")

        if vif is not None:
            st.subheader("Variance Inflation Factor")
            st.dataframe(vif.round(4), hide_index=True)


# ==========================================
# PAGE 4 - PRICE PREDICTION
# ==========================================

elif page == "◇ Dự đoán & tư vấn":

    st.header("Smart Price Prediction")

    left, right = st.columns([1, 1.2])

    with left:

        with st.form("prediction"):

            district = st.selectbox(
                "Khu vực",
                options["district"]
            )

            property_type = st.selectbox(
                "Loại hình",
                options["property_type"]
            )

            area = st.number_input(
                "Diện tích (m²)",
                min_value=1.0,
                value=50.0
            )

            a, b = st.columns(2)

            bedrooms = a.number_input(
                "Phòng ngủ",
                min_value=0,
                value=2
            )

            toilets = b.number_input(
                "WC",
                min_value=0,
                value=2
            )

            missing_bed = st.checkbox(
                "Không rõ số phòng ngủ"
            )

            missing_wc = st.checkbox(
                "Không rõ số WC"
            )

            legal = st.selectbox(
                "Mã pháp lý",
                options["legal_status"]
            )

            asking = st.number_input(
                "Giá đang rao (tỷ đồng)",
                min_value=0.01,
                value=2.0,
                step=0.1
            )

            submitted = st.form_submit_button(
                "PHÂN TÍCH & DỰ ĐOÁN",
                type="primary",
                use_container_width=True
            )

    with right:

        if submitted:

            features = {
                "area_m2": area,
                "bedrooms": np.nan if missing_bed else bedrooms,
                "toilets": np.nan if missing_wc else toilets,
                "district": district,
                "property_type": property_type,
                "legal_status": legal
            }

            try:
                result = analyze_property(
                    model,
                    info,
                    features,
                    asking
                )

                predicted = result[
                    "predicted_price_billion"
                ]

                a, b = st.columns(2)

                a.metric(
                    "Giá tham chiếu",
                    f"{predicted:.2f} tỷ"
                )

                b.metric(
                    "Chênh lệch giá",
                    f"{result['difference_percent']:.2f}%"
                )

                st.metric(
                    "Giá tham chiếu/m²",
                    f"{result['predicted_price_per_m2_million']:.2f} triệu"
                )

                prices = pd.DataFrame({
                    "Loai_gia": [
                        "Giá đang rao",
                        "Giá tham chiếu"
                    ],
                    "Gia": [asking, predicted]
                })

                chart(px.bar(
                    prices,
                    x="Loai_gia",
                    y="Gia",
                    color="Loai_gia",
                    text_auto=".2f",
                    title="Price Comparison"
                ))

                st.info(result["label"])
                st.write(result["advice"])
                st.warning(result["warning"])
                st.caption(result["disclaimer"])

                # Comparable listings
                similar = market[
                    (market["district"] == district) &
                    (market["property_type"] == property_type) &
                    (market["area_m2"].between(
                        area * 0.7,
                        area * 1.3
                    ))
                ].copy()

                similar = similar[
                    similar["area_m2"].notna()
                ]

                similar["area_distance"] = (
                    similar["area_m2"] - area
                ).abs()

                similar = (
                    similar.sort_values("area_distance")
                    .head(5)
                )

                st.subheader("Tin rao tương đồng")

                if similar.empty:
                    st.info("Không tìm thấy tin phù hợp.")
                else:
                    st.dataframe(
                        similar[[
                            "title",
                            "area_m2",
                            "price_billion",
                            "price_m2",
                            "url"
                        ]],
                        hide_index=True
                    )

                export_csv(
                    pd.DataFrame([{
                        **features,
                        **result
                    }]),
                    "prediction_result.csv"
                )

            except Exception as e:
                st.exception(e)

        else:
            st.info(
                "Nhập thông tin bên trái để bắt đầu phân tích."
            )

    st.caption(
        "Mã pháp lý giữ nguyên theo dữ liệu nguồn. "
        "Giá tham chiếu không phải kết quả thẩm định giá."
    )


# ==========================================
# PAGE 5 - PROPERTY SEARCH
# ==========================================

elif page == "⌕ Tìm kiếm bất động sản":

    st.header("Property Finder")

    a, b, c = st.columns(3)

    budget = a.number_input(
        "Ngân sách tối đa (tỷ đồng)",
        min_value=0.1,
        value=5.0
    )

    districts = b.multiselect(
        "Khu vực",
        options["district"]
    )

    types = c.multiselect(
        "Loại hình",
        options["property_type"]
    )

    min_area = st.slider(
        "Diện tích tối thiểu",
        0, 500, 30
    )

    found = market[
        (market["price_billion"] <= budget) &
        (market["area_m2"] >= min_area)
    ].copy()

    if districts:
        found = found[
            found["district"].isin(districts)
        ]

    if types:
        found = found[
            found["property_type"].isin(types)
        ]

    found = found.sort_values("price_billion")

    st.metric("Tin rao phù hợp", len(found))

    columns = [
        "title", "district", "property_type",
        "area_m2", "price_billion",
        "price_m2", "url"
    ]

    st.dataframe(
        found[columns],
        hide_index=True
    )

    export_csv(
        found[columns],
        "property_search.csv"
    )

    st.caption(
        "Kết quả tìm kiếm từ dataset, "
        "không phải dữ liệu tin rao trực tuyến theo thời gian thực."
    )


# ==========================================
# PAGE 6 - PROPERTY COMPARISON
# ==========================================

elif page == "⇄ So sánh bất động sản":

    st.header("Property Comparison")

    district = st.selectbox(
        "Chọn khu vực",
        options["district"]
    )

    candidates = market[
        market["district"] == district
    ].copy()

    labels = {
        i: (
            f"{row['title']} | "
            f"{row['price_billion']:.2f} tỷ | "
            f"{row['area_m2']:.0f} m²"
        )
        for i, row in candidates.iterrows()
    }

    selected = st.multiselect(
        "Chọn tối đa 5 bất động sản",
        list(labels.keys()),
        format_func=lambda i: labels[i],
        max_selections=5
    )

    if len(selected) < 2:
        st.info("Chọn ít nhất 2 bất động sản để so sánh.")

    else:

        chosen = candidates.loc[selected].copy()

        chosen["Property"] = [
            f"BĐS {i+1}"
            for i in range(len(chosen))
        ]

        st.dataframe(
            chosen[[
                "Property", "title", "district",
                "area_m2", "bedrooms", "toilets",
                "price_billion", "price_m2", "url"
            ]],
            hide_index=True
        )

        left, right = st.columns(2)

        with left:
            chart(px.bar(
                chosen,
                x="Property",
                y="price_billion",
                color="Property",
                title="So sánh tổng giá"
            ))

        with right:
            chart(px.bar(
                chosen,
                x="Property",
                y="price_m2",
                color="Property",
                title="So sánh giá trên m²"
            ))

        export_csv(
            chosen,
            "property_comparison.csv"
        )


st.divider()

st.caption(
    "BDS INTELLIGENCE PRO | IUH | "
    "DATA ANALYSIS PROGRAMMING | FINAL PROJECT 2026"
)
