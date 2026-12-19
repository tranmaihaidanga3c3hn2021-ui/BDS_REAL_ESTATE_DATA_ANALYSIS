# BDS Intelligence

Đề tài phân tích các yếu tố liên quan đến giá chào bán bất động sản và xây dựng hệ thống hỗ trợ dự đoán, tư vấn khách hàng. Case study CafeLand.vn, kết hợp dữ liệu tin rao Nhà Tốt. Đây là bản mốc để các thành viên tiếp tục kiểm tra và phát triển, chưa phải bản nộp cuối cùng.

## Cấu trúc dự án

| Vị trí | Nội dung |
|---|---|
| `BAI_1/` | Đề cương dự án và câu hỏi nghiên cứu |
| `BAI_2/`, `data/raw/`, `data/processed/` | Thu thập, tổ chức và kiểm tra dữ liệu |
| `BAI_3_EDA/`, `data/cleaned/` | Làm sạch, 11 biểu đồ của thành viên, phân tích và dữ liệu đầu vào mô hình |
| `src/`, `models/`, `outputs/`, `notebooks/` | Mã nguồn, mô hình, kết quả và notebook Bài 2, 4 |
| `bds_dashboard.py`, `bds_pro.py` | Giao diện phân tích, dự đoán và hỗ trợ so sánh |
| `docs/` | Từ điển dữ liệu, nhật ký hỗ trợ, góp ý và kiểm chứng |

## Chạy dự án

Từ thư mục dự án trên Windows, dùng môi trường Python đã có hoặc tạo môi trường mới:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Chạy giao diện bằng mô hình đã lưu:

```powershell
python -m streamlit run bds_pro.py --server.port 8505 --theme.base dark
```

Mở http://localhost:8505. Bản dự phòng: `python -m streamlit run bds_dashboard.py`.

Tái lập từ dữ liệu đã lưu, không thu thập trực tuyến:

```powershell
python src/04_organize_data.py
python BAI_3_EDA/03_eda.py --input data/processed/bds_organized.csv
```

Bài 3 tự cập nhật hai file CSV vào `data/cleaned/`. Có thể mở notebook `BAI_3_EDA/03_EDA.ipynb` bằng Jupyter và Run All. Mã nguồn chính là `BAI_3_EDA/bt3_eda.py`.

Trong V2, EDA loại 3 tin trùng nội dung và 73 ngoại lai, còn 4.401 tin Nhà Tốt; lưu cùng 1.546 dự án (5.947 dòng). Dashboard phân tích trên 4.401 tin đó. Dữ liệu Bài 4 giữ 4.477 tin trước lọc ngoại lai và điền thiếu, đã xác nhận khớp 6 biến, giá và mã tin của V1 nên không cần train lại.

**Chỉ khi thay đổi đầu vào mô hình**, chạy lại các bước sau từ thư mục dự án:

```powershell
python src/train_model.py
python src/train_advanced.py
python src/evaluate_model.py
python src/regularization.py
```

Sau đó đối chiếu năm mô hình và chạy lại notebook Bài 4. Không lấy giá trị điền thiếu hoặc hiệu chỉnh ngoại lai của bản EDA làm đầu vào học máy. Không dùng `price_per_m2_million` để dự đoán giá tổng.

## Giới hạn

Tập dữ liệu kết hợp có 6.023 bản ghi, trong đó 4.477 tin rao dùng được cho mô hình. 1.546 bản ghi CafeLand có độ đầy đủ thấp; giá dự án chưa xác minh được để trống. Không dự báo giá giao dịch. Ba cặp tin nghi trùng nội dung đã bỏ khỏi EDA nhưng chưa bỏ khỏi mô hình bản mốc; hai cặp trải qua cả Train và Test; tập Test đã được xem trong quá trình thử nghiệm, nên chưa phải đánh giá hoàn toàn độc lập. Mã pháp lý được giữ nguyên, chưa gán tên. Ngưỡng so sánh giá 10% chỉ là quy tắc thử nghiệm, MAE không phải khoảng tin cậy. Nhóm cần bổ sung phản hồi thực tế, tên và mức đóng góp, kiểm tra nguồn dữ liệu, GitHub và phần trình bày trước khi nộp.
