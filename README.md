# Nhánh thực nghiệm độc lập — dataset v2

Folder cha nằm trong Thuc_nghiem_v3; tên dataset là v2. Sáu bộ F × ba S × sáu model = **108 ô HPO và 108 ô retrain/test**. Mỗi ô HPO mới 30 trial COMPLETE (cap 40), seed duy nhất 42. Người nhận từng gói tự chạy cả hai vòng. Xem README từng gói để cài môi trường và dùng script sẵn.

| Gói | Nội dung |
|---|---|
| BAN_GIAO_DATA_TRAIN_DEV | 12 CSV: sáu F × Train/Dev; không có Test |
| BAN_GIAO_DATA_RETRAIN_TEST | 18 CSV: sáu F × Train/Dev/Test |
| BAN_GIAO_BASELINE | LR và DT, HPO + final |
| BAN_GIAO_ML | LSVC và LGBM, HPO + final |
| BAN_GIAO_DL | TabM và ANN–LSTM ARCH_V2, HPO + final |

Sáu F: F0, F1, F2_base, F2_gomcum, F2_phanvi, F2_gomcum_phanvi. F0 kế thừa nguyên F0 v1 + 9 VLE. F1 kế thừa F1 v1 + 9 VLE + 4 assessment. F2_base kế thừa F2 v1 + 13 cột đó, giữ hai nhóm cũ. Ba biến thể thêm khoảng cách K-means, phân vị theo học phần hoặc cả hai. Không dùng nhãn để fit cụm/phân vị.

Train 2013B+2013J: 11.806; Dev 2014B: 6.509; Test 2014J: 9.213. Cutoff hết ngày 27. Gói HPO fit feature học từ Train; gói final fit lại từ 18.315 lượt Train+Dev. CSV Train/Dev biến thể ở hai gói có thể khác giá trị bốn cột mới, đúng giao thức. Không trộn dữ liệu của hai gói khi fit.

S0 không trọng số; S1 balanced weights; S2 SMOTENC auto, k=5, seed42, không class weights. Với S2, giữ cách điền thiếu trước SMOTENC của ML v1, áp thống nhất cho DL; mẫu tổng hợp chỉ có trong tập fit và không ghi vào các CSV dữ liệu bàn giao. Các cột khoảng cách/phân vị của mẫu tổng hợp được nội suy như các biến số khác; chúng không nhất thiết thỏa chính xác công thức của lượt học thật. Đây là lựa chọn SMOTENC trong không gian feature của nhánh này.

## Chạy sau khi clone

Giữ năm folder cạnh nhau. Chọn một gói model, đọc README, tạo môi trường, chạy check → smoke → HPO → final → validator. Không có đường dẫn tuyệt đối cố định trong runner. Có thể đổi đường dẫn hai gói dữ liệu bằng CLI/script. Kiến trúc ANN–LSTM đã đối chiếu trong ARCHITECTURE_REVIEW.md.

## Dựng lại dữ liệu từ nguồn

`tools/build_handoffs.py` kế thừa nguyên các builder F3/F4/F5 và kiểm tra hash, giá trị nền V1. Chạy trên thư mục đầu ra mới; không ghi đè gói đang có:

```powershell
python -X utf8 -B tools/build_handoffs.py --v1-train-dev "<folder BAN_GIAO_DATA v1>" --v1-retrain-test "<folder BAN_GIAO_DATA_RETRAIN_TEST v1>" --raw "<folder CSV OULAD>" --output "<folder mới>"
```

Nếu dùng lại nhánh feature đã dựng, thay `--raw ...` bằng `--feature-branch "<FEATURES_F5/outputs>"`. Nguồn OULAD cần studentVle.csv, vle.csv, assessments.csv, studentAssessment.csv. V1 supplies cohort, cutoff, nhãn, split, feature gốc và hai nhóm cũ; nguồn không cần nằm trong repo mới. Các cột kế thừa được so sánh từng giá trị. Config và manifest SHA-256 đi kèm mỗi gói.

## Git và kết quả

`.gitignore` loại môi trường, cache và kết quả chạy. `.gitattributes` dùng Git LFS cho CSV và joblib. Cài Git LFS, chạy `git lfs install` trước khi add/commit; thành viên clone cần tải LFS để nhận dữ liệu thật. Repo chứa source/builders, config, CSV, pipeline feature, README và nguồn TabM kèm license; không đưa lịch sử chạy v1 hoặc .venv vào repo.

Thành viên trả toàn bộ results/ qua kênh artifact của nhóm hoặc một nhánh Git LFS riêng sau khi điều chỉnh ignore; không chỉ gửi best_params hoặc summary. Test 2014J đã được xem trong giai đoạn khám phá nhánh trước; báo cáo cần nêu rõ điều này, không coi nó là tập chưa từng tham gia định hướng thiết kế.
