# BAN_GIAO_DL — thực nghiệm dataset v2

Model: **TabM, ANN-LSTM**. Mỗi model chạy 6F × 3S = 18 ô; gói có 36 ô ở mỗi vòng. Khóa và retrain **tất cả** các ô.

## Cài môi trường

Dùng Python 3.13 như v1. Từ thư mục gói:

```powershell
python -m venv .venv
$py = Join-Path $PWD ".venv/Scripts/python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
```

DL dùng PyTorch. Sau khi tạo `.venv` và gán `$py`, cài torch trước khi chạy code DL. Với CUDA 12.6 tương thích môi trường v1:

```powershell
& $py -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip check
```

Nếu chỉ dùng CPU, thay index-url bằng `https://download.pytorch.org/whl/cpu`. Nếu GPU cần bản CUDA khác, chọn lệnh tương ứng tại https://pytorch.org/get-started/locally/ rồi dùng cùng môi trường đó cho cả HPO và final. Bản môi trường v1 nằm trong `references/environment_v1.json`. Nguồn TabM và dependency embedding được vendored kèm license, không cần git submodule. ANN–LSTM là ARCH_V2, giữ hidden 200, recurrent dropout 0,2, dropout 0,5, Dense 100. Chỉ tune batch và learning rate như v1.

HPO: max 100 epoch, min 15, patience 25; checkpoint theo Dev Macro-F1, tie theo recall Fail/Withdrawn rồi epoch sớm hơn. Final: fit mới Train+Dev đúng số `best_epoch` của trial thắng, seed 42. S2 oversample bảng feature trước one-hot và tạo chuỗi; áp cùng policy tiền xử lý S2 với ML. Cơ chế S2 DL là phần bổ sung của nhánh v2, kiến trúc/loss S0/S1 được kế thừa v1.

## Kiểm tra và chạy

Giữ hai folder dữ liệu nằm cạnh folder này. Mặc định không cần sửa path. `$py` phải là đường dẫn **file python.exe của môi trường**, không phải folder.

```powershell
& $py -X utf8 -B src/check.py
./run_all.ps1 -Python $py -Smoke
& $py -X utf8 -B src/check.py --results results_smoke --smoke --require-complete

# HPO: toàn bộ 36 ô, mỗi ô 30 COMPLETE, tối đa 40 attempts.
./run_dev.ps1 -Python $py
# Final: khóa đã kiểm tra, fit lại trên 2013B+2013J+2014B, chấm 2014J.
./run_final.ps1 -Python $py
& $py -X utf8 -B src/check.py --results results --require-complete
```

Hoặc `./run_all.ps1 -Python $py` để hoàn thành toàn bộ HPO trước khi chạy vòng cuối. Smoke dùng 72 lượt mỗi split (12/16/20/24 theo thứ tự nhãn) để kiểm tra SMOTENC thực sự tạo mẫu, 1 trial và 2 epoch DL; thư mục `results_smoke` riêng, không dùng điểm smoke cho báo cáo.

Nếu dữ liệu để nơi khác, `-TrainDev` trỏ tới **folder BAN_GIAO_DATA_TRAIN_DEV** và `-RetrainTest` trỏ tới **folder BAN_GIAO_DATA_RETRAIN_TEST**; mỗi folder phải chứa `config/`, `data/`, `metadata/`. Ví dụ:

```powershell
./run_all.ps1 -Python $py -TrainDev "D:/data/BAN_GIAO_DATA_TRAIN_DEV" -RetrainTest "D:/data/BAN_GIAO_DATA_RETRAIN_TEST" -Output "D:/results/BAN_GIAO_DL"
```

Kiểm tra với cùng đường dẫn: `src/check.py --train-dev <folder> --retrain-test <folder> --results <folder_ket_qua> --require-complete`.

Chạy một ô hoặc tiếp tục sau gián đoạn:

```powershell
& $py -X utf8 -B run_compact.py --stage dev --model "TabM" --feature F2_gomcum --condition S2
& $py -X utf8 -B run_compact.py --stage final --model "TabM" --feature F2_gomcum --condition S2
```

Chạy lại cùng lệnh sẽ resume study và sampler; ô khóa/hoàn thành hợp lệ được bỏ qua. Không đổi code, config, môi trường hay dữ liệu giữa chừng: muốn đổi, dùng output mới. Một ô chỉ cho phép một process. Nếu máy tắt đột ngột, kiểm tra process cũ đã dừng trước khi xóa `RUNNING.lock` của đúng ô rồi resume. Không chạy đồng thời nhiều lệnh cùng output root vì summary là bảng tổng hợp dùng chung. Với DL dùng `--device cpu` hoặc `--device cuda` nếu cần; mặc định tự chọn GPU khi có.

## Giao thức và đầu ra

- S0: không trọng số, không oversample. S1: balanced class weights. S2: SMOTENC auto, k_neighbors=5, seed=42, không class weights.
- Search space và budget giữ như v1. Chọn trial trong khoảng 0,001 so với Macro-F1 cao nhất, rồi ưu tiên risk_recall_mean và trial sớm hơn. Seed duy nhất 42.
- Biến thể F2 đã xuất riêng theo stage; HPO dùng thống kê Train, final dùng Train+Dev. Dùng toàn bộ cột mô hình theo config. SMOTENC chỉ tác động tập fit, Dev/Test giữ nguyên.

`results/dev/<model>/<F>/<S>/`: study.sqlite, sampler_state.pkl, trials.csv, trial_checkpoints/, best_params.json, selection_lock.json, pipeline.joblib, preprocessor.joblib, dev_metrics.json, dev_predictions.csv, confusion_matrix.csv, run_metadata.json, run.log. DL có thêm checkpoint.pt và training_history.csv.

`results/test/<model>/<F>/<S>/42/`: best_params.json, pipeline.joblib, preprocessor.joblib, test_metrics.json, test_predictions.csv, confusion_matrix.csv, run_metadata.json, completion.json, run.log; DL có thêm checkpoint/history. Pipeline model nhận feature đúng stage; phép biến đổi cụm/phân vị đi kèm ở gói dữ liệu `pipelines/`.

Hai vòng có `summary_dev.csv` và `summary_test.csv`. Metric: Macro-F1, Macro-Recall, Macro-Precision, accuracy, MCC, precision/recall/F1/support từng lớp và trung bình recall Fail/Withdrawn. Dự đoán có khóa lượt học; model có xác suất thì lưu xác suất theo thứ tự nhãn; LSVC lưu decision scores. Terminal in tham số trial, metric trial/ô, epoch DL và bảng tổng hợp; log được lưu cùng ô.

Nộp lại **toàn bộ folder results/**, gồm cả hai summary và cấu hình/model của từng ô. Không nộp `.venv/` hoặc `results_smoke/` như kết quả chính. Không dùng best_params/checkpoint v1 cho vòng final v2.


## Terminal gọn

Các script `run_all.ps1`, `run_dev.ps1`, `run_final.ps1` gọi `run_compact.py`: mỗi ô có dòng tiến độ, mỗi trial có Macro-F1/accuracy/risk recall kèm trial có Macro-F1 cao nhất hiện tại; không in epoch, bảng tổng hợp chỉ in cuối lượt chạy. Toàn bộ đầu ra gốc lưu trong `results/terminal_logs/` (smoke: `results_smoke/terminal_logs/`); metric JSON, prediction CSV, model và log từng ô vẫn đầy đủ.

Chạy riêng TabM, ví dụ: `python -X utf8 -B run_compact.py --model TabM --stage all --smoke` (chỉ áp dụng gói DL). Launcher nhận cùng các tham số với `src/run.py`. Muốn xem đầu ra gốc chi tiết, gọi trực tiếp `src/run.py`.

Thay đổi hiển thị này nằm ngoài `src/` và `config/`, nên không làm mất hiệu lực khóa cấu hình/kết quả trước đó. Có thể tiếp tục dùng thư mục output hiện tại. Nếu đang chạy, để lệnh hiện tại hoàn tất; lượt chạy kế tiếp bằng launcher/script mới sẽ hiển thị gọn.

`Best` hiển thị trial có Macro-F1 cao nhất trong lịch sử đã hoàn thành, kể cả khi resume. Trial khóa cuối cùng vẫn chọn theo quy tắc ngưỡng 0,001 và risk recall của v1; mọi epoch được ghi trong log đầy đủ.
