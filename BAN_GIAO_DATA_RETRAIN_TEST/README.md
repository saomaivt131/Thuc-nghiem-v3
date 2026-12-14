# BAN_GIAO_DATA_RETRAIN_TEST — dataset v2

Stage: `final`. `data/` chứa CSV sáu bộ F; `config/feature_sets.json` liệt kê chính xác các cột mô hình. Khóa `(code_module, code_presentation, id_student)`; nhãn `pa2_label`. Chỉ `code_module` trong ba khóa là feature. Không đưa split, id_student, code_presentation hoặc nhãn vào X.

Train = 2013B+2013J (11.806 lượt), Dev = 2014B (6.509); gói final có thêm Test = 2014J (9.213). Cutoff hết ngày 27. F0 kế thừa F0 v1 + 9 VLE; F1 kế thừa F1 v1 + 9 VLE + 4 assessment; F2_base kế thừa F2 v1 + 13 cột mới. Ba biến thể thêm 3 khoảng cách tâm cụm, 1 phân vị hoặc cả hai.

`pipelines/` lưu phép biến đổi cụm/phân vị đã fit: gói hpo chỉ học trên Train; gói final học lại trên Train+Dev. CSV đã có các cột biến thể nên không augment lần hai. Các pipeline này transform bảng F2_base; thêm `src/` của gói vào sys.path trước khi joblib.load. Dùng đúng phiên bản sklearn ghi trong metadata/provenance.json hoặc fit lại từ source ở môi trường mới.

`src/pa2_preprocessing.py` kế thừa nguyên pipeline ML v1; imputation/scaling/one-hot vẫn phải fit mới ở mỗi trial/final. DL dùng preprocessor tương ứng trong gói model. S2 được tạo lúc fit model, không có mẫu tổng hợp trong CSV bàn giao.

`metadata/data_manifest.csv` ghi SHA-256, số dòng/cột và split; `metadata/provenance.json` ghi hash nguồn và tập fit feature. Không mở CSV rồi ghi đè bằng Excel. Để kiểm tra, chạy `python -X utf8 -B src/check.py` từ một gói model bên cạnh. Xem README cha và tools/build_handoffs.py để dựng lại từ V1 và OULAD.
