# BAN_GIAO_TRANSFORMER — dataset v2, 6F × 3S

Gói chạy **FT-Transformer và T2G-Former**, 18 ô/model, **36 ô mỗi vòng**. Mỗi ô HPO 30 trial COMPLETE, tối đa 40 attempts, TPE startup=10, seed duy nhất 42. Sau đó khóa best_params từng ô và fit mới Train+Dev, chấm Test đủ 36 ô. Xem `ARCHITECTURE_REVIEW.md` để biết các nguồn tác giả và thay đổi phục vụ DS317.

## Dữ liệu và đường dẫn

Giữ ba folder cạnh nhau: `BAN_GIAO_TRANSFORMER`, `BAN_GIAO_DATA_TRAIN_DEV`, `BAN_GIAO_DATA_RETRAIN_TEST`. Cutoff hết ngày 27. Train 2013B+2013J có 11.806 lượt; Dev 2014B có 6.509; final fit trên 18.315 lượt rồi chấm Test 2014J có 9.213.

Sáu F là `F0`, `F1`, `F2_base`, `F2_gomcum`, `F2_phanvi`, `F2_gomcum_phanvi`. Các biến thể đã có cột cụm/phân vị, không augment lần hai. Gói HPO học feature từ Train; gói final học lại từ Train+Dev. Không dùng các CSV của gói HPO để fit final. S0: CE thường; S1: balanced class weights từ tập fit; S2: SMOTENC auto, k_neighbors=5, random_state=42, không class weights. SMOTENC chỉ áp lên tập fit trước khi mã hóa token, theo policy của nhánh ML/DL.

## Cài môi trường

Mở PowerShell tại **folder BAN_GIAO_TRANSFORMER vừa clone**, không cần đường dẫn tuyệt đối của máy tác giả. Dùng Python 3.13:

```powershell
python -m venv .venv
$py = Join-Path $PWD '.venv/Scripts/python.exe'
& $py -m pip install -r requirements.txt
# GPU tương thích CUDA 12.6:
& $py -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu126
# Nếu chạy CPU, thay cu126 trong URL trên bằng cpu; chỉ chạy một lệnh cài torch phù hợp.
& $py -m pip check
& $py -X utf8 -B src/check.py
```

`config/environment.json` ghim môi trường đã dùng kiểm thử. Torch kiểm phiên bản nền 2.13.0, cho phép hậu tố wheel CPU/CUDA. Bộ requirements này đã được kiểm cùng imbalanced-learn 0.14.1; không dùng môi trường kiểm thử cũ có các phiên bản khác. Không sao chép `.venv` từ máy khác. Nguồn kiến trúc nằm sẵn trong `vendor/`, không cần cài thêm package FT/T2G hay git submodule.

## Kiểm tra ngắn xuyên suốt

Smoke dùng cùng `src/experiment.py` với chạy chính thức: 2 HPO trial/ô, tối đa 2 epoch/trial; 72 lượt thật mỗi split với số mẫu bốn lớp 12/16/20/24 để S2 thật sự tạo mẫu. Nó khóa, retrain và chấm Test trên mẫu kiểm tra kỹ thuật. Không dùng điểm smoke cho báo cáo khoa học.

```powershell
./run_all.ps1 -Python $py -Smoke -Device cpu
& $py -X utf8 -B src/check.py --results results_smoke --smoke --require-complete --device cpu
```

Validator đối chiếu manifest, source lock, identity dữ liệu/code/môi trường, best_params, khóa Dev, metric, confusion matrix, toàn bộ khóa/nhãn thật với CSV nguồn, và nạp pipeline để tái tạo nhãn cùng xác suất. `--report <file.json>` lưu báo cáo nếu cần.

## Chạy HPO và retrain/test chính thức

```powershell
./run_dev.ps1 -Python $py -Device cuda
./run_final.ps1 -Python $py -Device cuda
& $py -X utf8 -B src/check.py --results results --require-complete --device cuda
```

Nếu dùng CPU, đổi `cuda` thành `cpu` ở cả ba lệnh. Hoặc `./run_all.ps1 -Python $py -Device cuda`: hoàn thành toàn bộ Dev trước rồi mới chạy final. Mỗi trial tối đa 100 epoch, tối thiểu 15, patience 25. Checkpoint theo Macro-F1 Dev; nếu bằng thì ưu tiên risk_recall_mean, rồi epoch sớm hơn. Chọn trial trong khoảng 0,001 so với Macro-F1 tốt nhất, ưu tiên risk_recall_mean rồi trial nhỏ hơn. Final fit mới đúng best_epoch của trial thắng, không dừng sớm theo Test.

Nếu dữ liệu ở nơi khác:

```powershell
./run_all.ps1 -Python $py -TrainDev 'D:/data/BAN_GIAO_DATA_TRAIN_DEV' -RetrainTest 'D:/data/BAN_GIAO_DATA_RETRAIN_TEST' -Output 'D:/results/TRANSFORMER' -Device cuda
```

`-Python` trỏ tới file python.exe; `-TrainDev` và `-RetrainTest` trỏ tới folder gói dữ liệu có `config/`, `data/`, `metadata/`; `-Output` là folder lưu kết quả. Validator nhận cùng đường dẫn qua `--train-dev`, `--retrain-test`, `--results`. Nếu giữ đúng bố cục các folder cạnh nhau thì không cần sửa đường dẫn dữ liệu.

Chạy một ô hoặc resume:

```powershell
& $py -X utf8 -B src/experiment.py --stage dev --model FT-Transformer --feature F1 --condition S1 --device cuda
& $py -X utf8 -B src/experiment.py --stage final --model FT-Transformer --feature F1 --condition S1 --device cuda
```

Thay model bằng `T2G-Former`, F/S theo phân công. Chạy lại cùng lệnh với cùng output, code, dữ liệu, môi trường và lựa chọn device để resume; ô đã khóa/hoàn thành hợp lệ được bỏ qua. Smoke và chính thức không dùng chung output. Một process cho mỗi output root. Nếu máy tắt đột ngột, xác nhận process cũ đã dừng rồi mới xóa RUNNING.lock của đúng ô và chạy lại. Không sửa trial budget/config trong một study đang chạy.

## Đầu ra cần giao lại

- `results/dev/<model>/<F>/<S>/`: study.journal, sampler_state.pkl, trials.csv, trial_checkpoints/, best_params.json, selection_lock.json, pipeline.joblib, preprocessor.joblib, checkpoint.pt, training_history.csv, dev_metrics.json, dev_predictions.csv, confusion_matrix.csv, run_metadata.json, run.log.
- `results/test/<model>/<F>/<S>/42/`: best_params.json, pipeline.joblib, preprocessor.joblib, checkpoint.pt, training_history.csv, test_metrics.json, test_predictions.csv, confusion_matrix.csv, run_metadata.json, completion.json, run.log.
- `results/`: summary_dev.csv, summary_test.csv và protocol.json.

Metric hai vòng cùng schema: Macro-F1, Macro-Recall, Macro-Precision, accuracy, MCC, precision/recall/F1/support từng lớp và risk_recall_mean. Dự đoán có ba khóa lượt học, nhãn thật, nhãn dự đoán và xác suất bốn lớp. Terminal và run.log ghi tham số trial, epoch/loss/điểm Dev, metric từng ô và summary. Nộp toàn bộ `results/` cùng bản config/requirements đã dùng.

`.gitattributes` giữ source/config ở LF; checksum nguồn còn chuẩn hóa CRLF→LF để clone trên Windows/Linux không làm sai hash. Với manifest dữ liệu có sẵn, chỉ chấp nhận khác biệt LF/CRLF của file text; CSV/joblib vẫn kiểm byte chính xác.

## Kiểm tra nguồn và pilot bổ sung

```powershell
& $py -X utf8 -B tests/check_architecture.py
& $py -X utf8 -B tests/pilot_full_data.py --output results_pilot --device cuda
```

Pilot bổ sung chỉ dùng Train/Dev thật, mỗi model một epoch trên F2_gomcum_phanvi/S2 và kiểm checkpoint replay. Nó không HPO, không mở Test và không thay best_params chính thức. `VERIFICATION.json` ghi các kiểm tra đã thực hiện trước bàn giao; chưa chạy HPO chính thức 30 trial/ô.
