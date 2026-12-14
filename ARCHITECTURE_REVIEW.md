# Đối chiếu ANN–LSTM ARCH_V2 và V1

Đã đối chiếu notebook tác giả: https://github.com/FatimaAlazazi/ANN-LSTM-model/blob/main/ANN-LSTM_model_18_5_2022.ipynb , hàm evaluate_model (raw lines 305–322), và src/models.py của hai gói v1.

Nguồn: LSTM(200, return_sequences=True, recurrent_dropout=0.2), Dropout(0.5), Dense(100, relu), Dense(4, softmax), Adam, categorical CE. ARCH_V2 giữ các lớp và thứ tự này, trả chuỗi, dùng recurrent dropout theo gate và chọn bước cuối cho nhãn DS317. V1 chỉ chạy LSTM trên chuỗi click một chiều rồi ghép static sau LSTM, không có recurrent dropout; hidden/dropout được tune.

Kết luận: ARCH_V2 gần cấu trúc lớp của tác giả hơn V1. Nó vẫn là adapter PyTorch trên 4 tuần, lặp static ở mỗi bước và chọn bước cuối; không tái lập nguyên dữ liệu, chuỗi gốc, TensorFlow hay điểm paper. Với loss ở bước cuối, tính Dense ở mọi bước không thêm loss ở các bước trước. Chưa kiểm chứng tương đương số học TensorFlow/PyTorch hoặc chất lượng dự báo; bám kiến trúc không đồng nghĩa chắc chắn có điểm cao hơn.
