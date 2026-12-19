# Bài 1. Định nghĩa vấn đề

**Đề tài:** Phân tích các yếu tố liên quan đến giá chào bán bất động sản và xây dựng hệ thống hỗ trợ dự đoán giá, tư vấn khách hàng (case study CafeLand.vn).

**Mục tiêu.** Người mua thường phải đối chiếu nhiều tin rao để tìm mức giá tham chiếu. Nhóm phân tích dữ liệu bất động sản và thử nghiệm mô hình hồi quy nhằm hỗ trợ công việc này. Sản phẩm chỉ ước tính giá chào bán, không phải giá giao dịch hay kết quả thẩm định.

**Câu hỏi nghiên cứu.** Vị trí, diện tích, loại hình, số phòng ngủ, số WC và mã pháp lý liên quan như thế nào đến giá chào bán? Mô hình nào có sai số thấp hơn khi kiểm định trên dữ liệu? Giá và đơn giá theo khu vực, loại hình khác nhau ra sao? Có thể dùng giá dự đoán và quy tắc so sánh để hỗ trợ khách hàng xem xét tin rao như thế nào?

**Dữ liệu và phạm vi.** Bản mốc sử dụng 6.023 bản ghi thu thập năm 2026, gồm 1.546 bản ghi dự án CafeLand và 4.477 tin rao Nhà Tốt. Mô hình chỉ sử dụng tin Nhà Tốt tại 22 khu vực mang nhãn địa bàn trong dữ liệu nguồn; dự án CafeLand được phân tích riêng vì thiếu giá từng căn và có độ đầy đủ thấp. Không phân tích tiện ích xung quanh khi chưa có dữ liệu phù hợp. Biến mục tiêu là `price_billion` (tỷ đồng); không dùng đơn giá tính từ biến mục tiêu làm đầu vào.

**Khả thi và phương án dự phòng.** Mã thu thập gốc dùng requests, BeautifulSoup cho CafeLand và truy vấn API cho Nhà Tốt. Rủi ro gồm thay đổi cấu trúc trang, phân trang, dữ liệu thiếu và giới hạn truy cập; cần kiểm tra điều kiện sử dụng, robots.txt và giới hạn tốc độ trước mỗi đợt thu thập. Nhà Tốt là nguồn bổ sung đã sử dụng; Batdongsan.com.vn và bộ dữ liệu mở là phương án dự phòng chưa triển khai. Bản mốc tái lập từ dữ liệu đã lưu, không cần gửi yêu cầu trực tuyến.

**Kế hoạch.** Bài 1 thống nhất câu hỏi; Bài 2 thu thập và tổ chức; Bài 3 làm sạch, phân tích; Bài 4 so sánh hồi quy tuyến tính, Ridge, Lasso, Random Forest, XGBoost bằng MAE, RMSE, R² và triển khai giao diện. Thành viên phụ trách Bài 1–2, Bài 3 và Bài 4 theo phân công thực tế của nhóm. Nhóm xác nhận tên, mức đóng góp và mốc bàn giao trước khi nộp.
