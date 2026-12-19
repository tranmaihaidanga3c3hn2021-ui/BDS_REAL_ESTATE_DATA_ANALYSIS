# Bài 3 – Phân tích khám phá dữ liệu

Mã chính `bt3_eda.py` của thành viên, đã chỉnh đường dẫn cho phù hợp cấu trúc dự án. `03_eda.py` giữ lệnh chạy tương thích bản V1.

## Chạy bằng Terminal (tại thư mục dự án)

```powershell
python BAI_3_EDA/03_eda.py --input data/processed/bds_organized.csv
```

Hoặc mở `BAI_3_EDA/03_EDA.ipynb` trong Jupyter Notebook/VS Code, chọn kernel có các thư viện trong requirements.txt rồi Run All.

- `bieu_do/`: 9 biểu đồ PNG và 2 biểu đồ HTML tương tác (mở HTML bằng trình duyệt).
- `tables/`: số lượng sau làm sạch, thiếu dữ liệu, giá theo loại/quận/khu vực, tương quan Spearman.
- `data/bds_cleaned.csv`: 5.947 bản ghi, gồm 4.401 tin Nhà Tốt đã lọc và 1.546 dự án CafeLand.
- `data/bds_model_input.csv`: 4.477 tin Nhà Tốt, trước lọc giá và điền thiếu để khớp mô hình bản mốc.
- `bt3_ghi_chu_va_insight.md`: nhận xét của thành viên, đã đối chiếu với dữ liệu Bài 2 trong V2.

Hai file CSV chính được cập nhật tự động vào `data/cleaned/` của dự án, không cần copy thủ công. Nếu cài pyarrow, code xuất thêm Parquet; nếu cài plotly, code tái tạo hai biểu đồ HTML. Bản ZIP đã kèm HTML khớp dữ liệu Nhà Tốt hiện tại, không kèm Parquet mới vì môi trường kiểm tra chưa có pyarrow. Dùng CSV vẫn chạy phân tích và mô hình được.

Lưu ý: hai số 4.401 (EDA) và 4.477 (mô hình bản mốc) là hai mục đích sử dụng khác nhau. Không sử dụng price_per_m2_million, log_gia hoặc cột EDA đã điền thiếu làm đặc trưng dự đoán giá.
