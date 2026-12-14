# Đối chiếu kiến trúc với tác giả

Nguồn được tải trực tiếp và khóa commit trong `references/upstream_sources.json`:

- FT-Transformer: https://github.com/yandex-research/rtdl-revisiting-models/tree/e3ed46cac38568785289d8fa16b8cfa585bde27e ; `package/rtdl_revisiting_models.py`, phiên bản 0.0.2.
- T2G-Former: https://github.com/jyansir/t2g-former/tree/3ad093d7967b726b265606251ec267daa0756427 ; `bin/t2g_former.py`, `run_t2g.py`, `lib/deep.py`, và cấu hình default.

Mã kiến trúc trong `vendor/` khớp AST với nguồn đã tải. Cả hai dùng tokenizer riêng cho biến liên tục và biến danh mục, token đọc kết quả, khối attention/FFN của tác giả và head bốn logits. `src/models.py` chỉ cung cấp số chiều dữ liệu, cardinality, bốn lớp và tham số HPO.

FT giữ implementation `FTTransformer`, cấu hình 8 attention heads, ReGLU và cách chia nhóm weight decay bằng `make_parameter_groups()` của tác giả. T2G giữ FR-Graph, column embeddings, cross-level readout, `sym_weight=True`, `sym_topology=False`, `nsi=True`, pre-normalization, ReGLU, khởi tạo Kaiming, không nén KV. Optimizer T2G chia đúng ba nhóm: nhóm weight decay; column head/tail có learning rate riêng và decay=0; tokenizer/norm/bias decay=0. `src/lib.py` chỉ cung cấp các activation tương ứng `lib/deep.py`, tránh import bộ benchmark cũ của tác giả.

Trial đầu dùng kiến trúc tham chiếu 3 block/layer, width 192, attention dropout 0,2 và FFN dropout 0,1. T2G bổ sung width 192 vào search space đã có để cấu hình tham chiếu thật sự nằm trong miền HPO; các width 64/96/128 vẫn được giữ. Không bật `froze_later`, vốn là lựa chọn tùy chọn của runner tác giả. Batch size, learning rate và các tham số HPO nằm trong config của gói.

Các thay đổi phục vụ DS317: dự báo bốn nhãn của lượt học tại cutoff 27, split theo kỳ, imputation/scaling/mã hóa danh mục kế thừa giao thức nhóm, HPO theo Macro-F1 Dev, S1 class weights, S2 SMOTENC và fit lại Train+Dev. Tác giả T2G dùng quantile normalization cho benchmark; ở đây giữ StandardScaler của nhánh DL để thống nhất giao thức. Do đó đây là dùng kiến trúc tác giả trên dữ liệu nhóm, không tái lập nguyên điểm benchmark của bài báo.

`tests/check_architecture.py` kiểm AST, phân hoạch toàn bộ tham số optimizer không trùng/không thiếu, learning rate/decay T2G và shape đầu ra. `tests/pilot_full_data.py` kiểm huấn luyện S2 trên Train đầy đủ và tái tạo dự đoán Dev từ checkpoint. Các kiểm tra này không chứng minh hai framework hoặc hai môi trường GPU khác nhau cho kết quả bitwise giống nhau.
