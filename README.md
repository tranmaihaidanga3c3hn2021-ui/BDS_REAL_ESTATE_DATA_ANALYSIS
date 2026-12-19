
# BDS INTELLIGENCE PRO

## 1. Giới thiệu đề tài

**Đề tài:** Mô hình phân tích các yếu tố ảnh hưởng đến giá bất động sản và xây dựng hệ thống hỗ trợ dự đoán giá, tư vấn khách hàng.

- Trường: Đại học Công nghiệp TP. Hồ Chí Minh (IUH)
- Môn học: Lập trình phân tích dữ liệu
- Giảng viên hướng dẫn: Nguyễn Hữu Tình
- Nhóm thực hiện: Nhóm 10

## 2. Thành viên và phân công

| STT | Họ và tên | MSSV | Nội dung thực hiện |
|---|---|---|---|
| 1 | Nguyễn Minh Hoàng | 24733351 | Xác định đề tài, thu thập và tổ chức dữ liệu |
| 2 | Trương Hoàng Minh Nhật | 24698081 | Tiền xử lý và phân tích khám phá dữ liệu |
| 3 | Trần Mai Hải Đăng | 24686621 | Xây dựng mô hình, hỗ trợ EDA và Dashboard |

## 3. Mục tiêu nghiên cứu

- Thu thập và chuẩn hóa dữ liệu bất động sản.
- Phân tích các yếu tố ảnh hưởng đến giá bất động sản.
- Xây dựng và so sánh các mô hình dự đoán giá.
- Xây dựng Dashboard hỗ trợ phân tích thị trường và tư vấn khách hàng.

## 4. Tổng quan dữ liệu

Dữ liệu được thu thập từ CafeLand và Nhà Tốt.

| Nội dung | Số lượng |
|---|---:|
| Tổng số bản ghi | 6.023 |
| Dữ liệu CafeLand | 1.546 |
| Dữ liệu Nhà Tốt | 4.477 |
| Dữ liệu Nhà Tốt sau làm sạch phục vụ EDA | 4.401 |
| Dữ liệu sử dụng cho mô hình | 4.477 |
| Tập huấn luyện | 3.581 |
| Tập kiểm tra | 896 |

Dữ liệu CafeLand được sử dụng để tham khảo và phân tích tổng quan. Mô hình dự đoán sử dụng dữ liệu Nhà Tốt có thông tin giá rao bán phù hợp.

## 5. Cấu trúc dự án

```text
BDS_REAL_ESTATE_DATA_ANALYSIS/
├── 01_PROJECT_OVERVIEW/
├── 02_DATA_COLLECTION/
├── 03_EXPLORATORY_DATA_ANALYSIS/
├── data/
├── docs/
├── logs/
├── models/
├── notebooks/
├── outputs/
├── src/
├── bds_dashboard.py
├── bds_pro.py
├── requirements.txt
└── README.md
```

## 6. Nội dung thực hiện

### Câu 1: Xác định đề tài
Xác định bài toán, mục tiêu, phạm vi nghiên cứu và kế hoạch thực hiện.

### Câu 2: Thu thập và tổ chức dữ liệu
Thu thập dữ liệu, chuẩn hóa cấu trúc và lưu trữ dữ liệu phục vụ phân tích.

### Câu 3: Phân tích khám phá dữ liệu (EDA)
Xử lý dữ liệu thiếu, trùng lặp, ngoại lai; phân tích phân bố, tương quan và trực quan hóa dữ liệu.

### Câu 4: Xây dựng và đánh giá mô hình
Tiền xử lý dữ liệu bằng Pipeline, chia tập Train/Test, huấn luyện mô hình, tối ưu tham số và đánh giá kết quả.

## 7. Kết quả mô hình

Đơn vị MAE và RMSE: tỷ đồng.

| Mô hình | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|
| Linear Regression | 3.3072 | 3.3871 | 8.5678 | 0.4105 |
| Ridge Regression | 3.2702 | 3.3440 | 8.5752 | 0.4094 |
| Lasso Regression | 3.2835 | 3.3625 | 8.5635 | 0.4111 |
| Random Forest | 2.5061 | 2.4494 | 7.3084 | 0.5710 |
| XGBoost | 2.4871 | 2.5545 | 8.1021 | 0.4728 |

XGBoost được lựa chọn dựa trên kết quả Cross-Validation MAE. Random Forest đạt kết quả tốt hơn trên tập kiểm tra.

## 8. Chức năng hệ thống

- Tổng quan dữ liệu bất động sản.
- Phân tích thị trường theo khu vực.
- So sánh kết quả các mô hình.
- Dự đoán giá bất động sản.
- Hỗ trợ tư vấn khách hàng.
- Tìm kiếm và so sánh bất động sản.

## 9. Hướng dẫn cài đặt và sử dụng

### Tải mã nguồn

```bash
git clone https://github.com/tranmaihaidanga3c3hn2021-ui/BDS_REAL_ESTATE_DATA_ANALYSIS.git
cd BDS_REAL_ESTATE_DATA_ANALYSIS
```

### Cài đặt thư viện

```bash
python -m pip install -r requirements.txt
```

### Chạy Jupyter Notebook

```bash
python -m jupyter notebook
```

Mở các notebook tương ứng:

- Câu 2: notebooks/02_Data_Acquisition.ipynb
- Câu 3: 03_EXPLORATORY_DATA_ANALYSIS/03_EDA.ipynb
- Câu 4: notebooks/04_Modeling_Evaluation.ipynb

### Chạy Dashboard

```bash
python -m streamlit run bds_pro.py --server.port 8505
```

Truy cập: http://localhost:8505

## 10. Công nghệ sử dụng

Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Scikit-learn, XGBoost, Streamlit và Jupyter Notebook.

## 11. Hạn chế và hướng phát triển

- Dữ liệu chủ yếu phản ánh giá rao bán, chưa phải giá giao dịch thực tế.
- Một số thuộc tính bất động sản còn thiếu.
- Chưa khai thác đầy đủ thông tin quy hoạch, vị trí chi tiết và chất lượng công trình.
- Sai số dự đoán còn tương đối lớn.
- Cần kiểm tra thêm nguy cơ trùng lặp dữ liệu giữa tập huấn luyện và tập kiểm tra.

Trong tương lai, hệ thống có thể được cải thiện bằng cách mở rộng nguồn dữ liệu, bổ sung đặc trưng và tối ưu mô hình.

Kết quả dự đoán chỉ mang tính tham khảo, không thay thế kết quả thẩm định giá chuyên nghiệp.

---

**Nhóm 10 - Đại học Công nghiệp TP. Hồ Chí Minh**
