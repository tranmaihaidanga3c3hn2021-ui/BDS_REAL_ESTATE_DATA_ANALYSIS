# Ghi chú xử lý và insight (Bài tập 3)

## Xử lý dữ liệu
| Việc | Cách làm | Lý do |
|---|---|---|
| Nguồn | Phân tích giá trên Nhà Tốt (4.477 tin đầu vào) | Giá CafeLand cấp dự án chưa được xác minh |
| Tin trùng (3) | Bỏ | Trùng tiêu đề, diện tích, giá, quận |
| bedrooms (thiếu khoảng 11%), toilets (khoảng 35%) | Trung vị theo quận + loại hình, chỉ cho nhà ở và căn hộ, có cột đánh dấu `_da_dien` | Đất và mặt bằng không áp dụng số phòng. toilets điền nhiều nên cần thận trọng khi dùng |
| legal_status (khoảng 22%) | Điền 0 = không ghi | Là mã phân loại chưa rõ nghĩa, điền mode sẽ làm lệch |
| Ngoại lai (73 tin) | Loại nếu ngoài 3×IQR trên log của diện tích, giá hoặc giá/m², theo loại hình | Phân bố lệch phải; ngưỡng 3×IQR chỉ bỏ giá trị rất cực đoan. Loại cả dòng để giá, diện tích, giá/m² vẫn khớp nhau |
| Còn lại | 4401 tin Nhà Tốt (+1546 dự án CafeLand lưu kèm) | |
| Giá tổng CafeLand | Để trống trong bản sạch | Chưa xác minh được giá và đơn vị ở nguồn dự án |

## Insight (dưới mỗi biểu đồ)
**01. Phân bố giá.** Trung vị 5,2 tỷ và phân bố lệch phải. Nguồn cung phổ biến ở tầm vài tỷ, còn nhóm vài chục tỷ là thị trường ngách. Có thể thử biến log(giá) ở lần huấn luyện tiếp theo; bản mốc Bài 4 dự đoán giá gốc.

**02. Phân bố diện tích.** Trung vị 60 m², phần lớn là sản phẩm nhỏ. Người bán diện tích lớn hướng tới nhóm khách hẹp hơn.

**03. Giá/m² theo quận.** Quận 5, 3, 1 có trung vị khoảng 181-207 triệu/m², Củ Chi khoảng 4 triệu/m². Vị trí tạo chênh lệch rất lớn, nên định giá phải so trong cùng khu vực. Quận ít tin cần đọc thận trọng.

**04. Giá theo loại hình.** Trung vị căn hộ 3,3 tỷ, đất 4,4 tỷ, nhà ở 5,7 tỷ. Căn hộ là lựa chọn dễ tiếp cận hơn về tổng giá. Văn phòng/mặt bằng là 12 tỷ nhưng chỉ có 27 tin.

**05. Giá và diện tích.** Giá tăng theo diện tích nhưng phân tán rộng. Đất có cụm diện tích lớn, giá thấp, nên không nên định giá chỉ bằng diện tích.

**06. Tương quan.** Tương quan hạng Spearman của giá với số phòng ngủ là 0,63 và với diện tích là 0,46. Diện tích lớn đi kèm giá/m² thấp hơn (-0,35), một phần do cách tính giá/m².

**07. Số tin theo quận.** Bình Tân, Quận 12, Thủ Đức có nhiều tin nhất, cho thấy nguồn cung rao bán trong mẫu tập trung ở đây. Mô hình sẽ học các khu này tốt hơn khu ít tin như Cần Giờ.

**08. Số tin theo loại hình.** Nhà ở chiếm khoảng 75% mẫu. Kết luận cho văn phòng/mặt bằng chưa đủ tin cậy.

**09. Diện tích hai nguồn.** Trung vị diện tích CafeLand là 18.456,3 m² (357 dự án có diện tích hợp lệ), Nhà Tốt là 60 m². Hai nguồn khác cấp dữ liệu (dự án và từng căn), nên không gộp để phân tích giá - diện tích.

**10. Treemap khu vực.** Trung vị giá/m²: trung tâm 149,5, cận trung tâm 115,1, vùng ven 66,3 triệu. Trung tâm đắt hơn vùng ven khoảng 2,3 lần; diện tích ô cho thấy nơi nào nhiều lựa chọn.

**11. Giá theo quận (tương tác).** Trung vị tổng giá: trung tâm 6,9, cận trung tâm 5,8, vùng ven 4,5 tỷ. Người mua ngân sách thấp có nhiều khả năng tìm được sản phẩm ở vùng ven, nhưng nên rê chuột xem độ phân tán từng quận.

## Feature engineering cho Bài tập 4
nhom_khu_vuc (quy ước trong code), phong_ngu_tren_100m2, log_dien_tich, log_gia (mục tiêu), ma_quan (Label), one-hot loại hình và khu vực. Không dùng giá/m² làm đầu vào vì gây rò rỉ mục tiêu. Đây là các biến thử nghiệm trong EDA. Bài 4 dùng sáu biến gốc: diện tích, phòng ngủ, WC, quận/huyện, loại hình, pháp lý; mục tiêu là giá chào bán (tỷ đồng). Các phép điền thiếu và mã hóa được học trên tập Train. Tập 4.401 tin sau lọc dùng để phân tích; bản mốc Bài 4 giữ 4.477 tin trước lọc ngoại lai và trùng nội dung để đối chiếu kết quả. Hai cặp tin nghi trùng xuất hiện ở cả Train và Test, cần xử lý khi hoàn thiện đánh giá chính thức.

## Biên bản peer review (tự điền sau khi chấm chéo)
| Nhóm góp ý | Biểu đồ | Góp ý | Nhóm mình đã chỉnh gì |
|---|---|---|---|
| | | | |
