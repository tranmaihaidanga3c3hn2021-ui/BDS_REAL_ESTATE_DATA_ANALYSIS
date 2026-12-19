# Ghi nhận xử lý dữ liệu Bài 3

Dữ liệu đầu vào: 6.023 bản ghi (4.477 Nhà Tốt, 1.546 CafeLand).
- Bỏ 3 tin trùng tiêu đề, diện tích, giá và quận trong tập EDA.
- Lọc 73 tin ngoại lai theo log-IQR (3×IQR) theo từng loại hình.
- Điền phòng ngủ, WC bằng trung vị quận + loại hình, có cột đánh dấu; đất và mặt bằng giữ trống khi không có số phòng.
- Pháp lý Nhà Tốt không ghi: mã 0 chỉ trong EDA; giá và pháp lý CafeLand giữ theo nguyên tắc Bài 2.
- Còn 4.401 tin Nhà Tốt để trực quan hóa, 5.947 bản ghi khi lưu thêm dự án CafeLand.

Đầu vào mô hình tách riêng: 4.477 tin trước lọc theo giá và điền thiếu, cùng mã tin, 6 biến và mục tiêu với bản V1. Giá trị thiếu xử lý trong pipeline trên tập Train. Hai cặp có nội dung nghi trùng giữa Train/Test ở bản mốc, cần lưu ý khi diễn giải kết quả. Không tuyên bố dữ liệu đã hoàn toàn loại hết trùng hay Test hoàn toàn độc lập.
