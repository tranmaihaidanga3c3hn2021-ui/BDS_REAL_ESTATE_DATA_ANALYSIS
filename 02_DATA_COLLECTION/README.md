# Bài 2. Thu thập và tổ chức dữ liệu

Dữ liệu đã lưu gồm 1.546 bản ghi dự án CafeLand và 4.477 tin Nhà Tốt. Mã thu thập có trong thư mục src; bản mốc không thu thập lại trên mạng. Kiểm tra mã và chính sách truy cập của website trước khi chạy một đợt mới. Kết quả thu thập mới không được tự động nhập vào bản mốc.

Chạy `python src/04_organize_data.py` từ thư mục dự án để tạo dữ liệu CSV, JSON, Excel, Parquet (cần pyarrow) và bảng kiểm tra chất lượng. Mã trước đây đã lấy một con số từ mô tả dự án và giả định 70 m² để tính giá. Bản này bỏ phép tính đó: giá dự án chưa xác minh được để trống, chỉ chuyển diện tích có đơn vị rõ. Tin Nhà Tốt giữ nguyên dữ liệu đầu vào mô hình.

Mở `notebooks/02_Data_Acquisition.ipynb` để xem thống kê, nguồn, các trường dữ liệu và kết quả so sánh định dạng. Bảng thời gian đọc là trung vị ba lượt chạy trên máy thực hiện, không phải đặc tính cố định của định dạng. Xem `docs/data_dictionary.md` để hiểu các cột.

Bản mốc đạt 6.023 dòng và 13 cột về quy mô dữ liệu kết hợp, nhưng chỉ 4.477 tin có thể dùng cho hồi quy. Các dự án chưa đủ trường không được tính là tin rao hợp lệ. Chưa bổ sung thêm tin, chưa xác minh ý nghĩa mã pháp lý và chưa kiểm tra lại crawler trực tuyến.
