# Từ điển dữ liệu

Bảng dữ liệu kết hợp hai nguồn có cùng tên cột nhưng đối tượng quan sát khác nhau. Nhà Tốt là tin rao; CafeLand là bản ghi cấp dự án, không phải từng căn nhà. Các số liệu CafeLand không đủ căn cứ được để trống.

| Cột | Kiểu | Đơn vị | Nội dung và nguồn |
|---|---|---|---|
| listing_id | Chuỗi | | Mã tin Nhà Tốt hoặc mã dự án có tiền tố CF_ |
| title | Chuỗi | | Tiêu đề tin hoặc tên dự án thu thập được |
| property_type | Phân loại | | Loại hình theo nguồn, chưa gộp các loại hình dự án và tin rao |
| district | Phân loại | | Nhãn quận/huyện của tin Nhà Tốt; địa chỉ nguồn CafeLand, không so sánh trực tiếp |
| region | Chuỗi | | Khu vực theo nguồn; CafeLand chỉ gắn TP.HCM khi chuỗi địa chỉ có dấu hiệu tương ứng, trường khác chưa xác định |
| area_m2 | Số thực | m² | Diện tích tin rao Nhà Tốt; tổng diện tích CafeLand khi có đơn vị rõ, ha đổi sang m² |
| bedrooms | Số nguyên có thể thiếu | Phòng | Số phòng ngủ Nhà Tốt |
| toilets | Số nguyên có thể thiếu | Phòng | Số WC Nhà Tốt |
| legal_status | Phân loại | | Mã 1–6 của Nhà Tốt, chưa xác minh tên từng mã; văn bản pháp lý dự án CafeLand |
| price_billion | Số thực | Tỷ đồng | Giá chào bán Nhà Tốt, từ price_vnd, làm tròn 3 chữ số theo Bài 2; giá dự án CafeLand để trống |
| price_per_m2_million | Số thực | Triệu đồng/m² | Giá chào bán chia diện tích, dùng EDA; không dùng dự đoán giá tổng |
| url | Chuỗi | | Đường dẫn nguồn để đối chiếu |
| source | Phân loại | | cafeland.vn hoặc nhatot.com |

Dữ liệu thô Nhà Tốt còn giữ ward, floors, price_text, list_time và price_vnd. Dữ liệu thô CafeLand giữ văn bản diện tích, tiến độ, tiện ích, pháp lý và URL. Không tự suy ra ngày đăng chính xác từ các chuỗi thời gian tương đối. Bảng `02_DATA_COLLECTION/tables/data_quality.csv` cho biết số và tỷ lệ thiếu theo từng nguồn. `cafeland_review.csv` lưu nội dung phục vụ xác minh giá và diện tích. Bài 3 lưu bản EDA và bản đầu vào mô hình riêng; Bài 4 học các phép điền thiếu và chuẩn hóa từ tập huấn luyện.

## Các cột bổ sung trong Bài 3

| Cột | Ý nghĩa |
|---|---|
| bedrooms_da_dien, toilets_da_dien | Đánh dấu ô số phòng được điền trung vị trong EDA |
| nhom_khu_vuc | Quy ước Trung tâm, Cận trung tâm, Vùng ven |
| phong_ngu_tren_100m2 | Số phòng ngủ theo 100 m² |
| log_dien_tich, log_gia | Log diện tích và giá; log_gia là biến mục tiêu thử nghiệm |
| ma_quan | Mã số quận/huyện (Label Encoding thử nghiệm) |
| property_type_*, nhom_khu_vuc_* | Mã hóa one-hot để khám phá |
| legal_note | Văn bản pháp lý gốc ở CafeLand; pháp lý Nhà Tốt 0 chỉ là thiếu trong EDA |

Các cột phát sinh trên không được sử dụng trực tiếp trong mô hình bản mốc. Biểu đồ thị trường lấy từ bản EDA riêng.
