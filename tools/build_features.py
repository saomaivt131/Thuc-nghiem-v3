"""Build the V1 F3/F4 extension on the fixed day-28 cohort."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parents[1]
BASE = WORKSPACE / "BAN_GIAO_DATA_RETRAIN_TEST"
RAW = WORKSPACE / "DATA_OULAD"
OUTPUT = PROJECT / "outputs"
VERSION = "BML-V1-F3F4-day28-v1.0.0"
CUTOFF_DAY = 27
KEYS = ["code_module", "code_presentation", "id_student"]
SPLITS = {"train": (11806, {"2013B", "2013J"}), "dev": (6509, {"2014B"}), "test": (9213, {"2014J"})}
F3_COLUMNS = ["days_since_last_vle", "active_rate_last_7d", "active_rate_change_7d",
              "max_gap_between_active_days", "log_click_change_w4_w3"]
F4_COLUMNS = ["days_since_latest_required_due", "oldest_unsubmitted_due_age",
              "vle_change_around_due", "recent_vle_x_no_due"]
RAW_NAMES = ["studentVle.csv", "assessments.csv", "studentAssessment.csv"]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_text_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def read_base():
    manifest = read_text_table(BASE / "metadata" / "data_manifest.csv").set_index("file")
    if not manifest.index.is_unique:
        raise ValueError("Manifest V1 có tên file bị trùng.")
    base_paths = ["config/feature_sets.json", "src/pa2_preprocessing.py",
                  *(f"data/F2_{split}.csv" for split in SPLITS)]
    hashes = {name: sha256(BASE / name) for name in base_paths}
    for name, digest in hashes.items():
        if manifest.at[name, "sha256"] != digest or manifest.at[name, "cutoff_day_inclusive"] != "27":
            raise ValueError(f"Nguồn V1 sai hash hoặc cutoff: {name}.")
    contract = json.loads((BASE / "config" / "feature_sets.json").read_text(encoding="utf-8"))
    if contract["cutoff_day_inclusive"] != CUTOFF_DAY or contract["keys"] != KEYS:
        raise ValueError("Contract V1 không khớp khóa hoặc cutoff 28.")
    tables = {}
    for split, (rows, periods) in SPLITS.items():
        name = f"data/F2_{split}.csv"
        frame = read_text_table(BASE / name)
        if (len(frame) != rows or set(frame.code_presentation) != periods
                or not frame.dataset_split.eq(split.capitalize()).all() or frame[KEYS].eq("").any().any()
                or frame.duplicated(KEYS).any()):
            raise ValueError(f"F2 khác cohort V1 tại {name}.")
        tables[split] = frame
    return tables, contract, hashes


def activity_matrix(cohort, chunk_size):
    active = np.zeros((len(cohort), CUTOFF_DAY + 1), dtype=bool)
    columns = KEYS + ["date", "sum_click"]
    for chunk in pd.read_csv(RAW / "studentVle.csv", usecols=columns, chunksize=chunk_size,
                             na_values="?", encoding="utf-8-sig"):
        observed = chunk.loc[chunk.date.between(0, CUTOFF_DAY) & chunk.sum_click.gt(0)]
        observed = observed.merge(cohort, on=KEYS, validate="many_to_one")
        observed = observed.loc[observed.date.ge(observed.registered_day)]
        # A repeated log for a student-day has no effect on the activity flag.
        active[observed.row_id.to_numpy(dtype=int), observed.date.to_numpy(dtype=int)] = True
    return active


def vle_features(active, registered_day, week3, week4):
    days = np.arange(CUTOFF_DAY + 1)
    last = np.where(active, days, -1).max(axis=1)
    recency = np.where(last >= 0, CUTOFF_DAY - last, np.nan)
    eligible = days >= registered_day[:, None]
    recent_start = CUTOFF_DAY - 6
    earlier_start = CUTOFF_DAY - 13
    recent_count = active[:, recent_start:].sum(axis=1)
    recent_rate = recent_count / eligible[:, recent_start:].sum(axis=1)
    earlier_count = active[:, earlier_start:recent_start].sum(axis=1)
    complete = registered_day <= earlier_start

    previous = np.full(len(active), -1)
    largest_gap = previous.copy()
    for day, active_today in enumerate(active.T):
        gap = np.where(active_today & (previous >= 0), day - previous - 1, -1)
        largest_gap = np.maximum(largest_gap, gap)
        previous[active_today] = day

    return pd.DataFrame(dict(zip(F3_COLUMNS, (
        recency, recent_rate, np.where(complete, recent_rate - earlier_count / 7, np.nan),
        np.where(largest_gap >= 0, largest_gap, np.nan),
        np.where(complete, np.log1p(week4) - np.log1p(week3), np.nan),
    ))))


def required_due_dates(cohort, expected):
    course_keys = KEYS[:2]
    schedule = pd.read_csv(RAW / "assessments.csv", usecols=course_keys + ["id_assessment", "date"],
                           na_values="?").rename(columns={"date": "due_day"})
    submissions = pd.read_csv(RAW / "studentAssessment.csv",
                              usecols=["id_assessment", "id_student", "date_submitted", "is_banked"],
                              na_values="?")
    if schedule.id_assessment.duplicated().any() or submissions.duplicated(["id_assessment", "id_student"]).any():
        raise ValueError("Khóa assessment hoặc submission bị trùng.")
    observed = submissions.loc[submissions.date_submitted.le(CUTOFF_DAY)]
    due = cohort.merge(schedule.loc[schedule.due_day.le(CUTOFF_DAY)], on=course_keys, validate="many_to_many")
    due = due.loc[due.due_day.ge(due.registered_day)].merge(
        observed, on=["id_assessment", "id_student"], how="left", validate="one_to_one",
    )
    due = due.loc[~due.is_banked.eq(1)]
    rows = pd.RangeIndex(len(cohort))
    required = due.groupby("row_id").due_day
    missing = due.loc[due.date_submitted.isna()].groupby("row_id").due_day
    counts = required.size().reindex(rows, fill_value=0)
    missed = missing.size().reindex(rows, fill_value=0)
    for actual, column in [(counts, "n_assessments_due_by_day27"), (missed, "n_missed_due_by_day27"),
                           (counts.gt(0).astype(int), "has_assessment_opportunity_by_day27")]:
        if not np.array_equal(actual.to_numpy(), expected[column].to_numpy(dtype=int)):
            raise ValueError(f"Đối chiếu lịch và bài nộp không khớp cột F2 {column}.")
    return required.max().reindex(rows).to_numpy(), missing.min().reindex(rows).to_numpy()


def deadline_features(active, registered_day, latest, oldest_missed, recent_rate):
    day = np.arange(CUTOFF_DAY + 1)
    registered = day >= registered_day[:, None]
    offset = day - latest[:, None]
    before = registered & (offset >= -7) & (offset <= -1)
    after = registered & (offset >= 1) & (offset <= 7)
    n_before, n_after = before.sum(axis=1), after.sum(axis=1)
    enough = (n_before >= 3) & (n_after >= 3)
    change = np.full(len(active), np.nan)
    change[enough] = ((active & after).sum(axis=1)[enough] / n_after[enough]
                      - (active & before).sum(axis=1)[enough] / n_before[enough])
    return pd.DataFrame(dict(zip(F4_COLUMNS, (
        CUTOFF_DAY - latest, CUTOFF_DAY - oldest_missed, change,
        np.where(np.isnan(latest), recent_rate, 0.0),
    ))))


def validate_features(additions, tables):
    rates = ["active_rate_last_7d", "recent_vle_x_no_due"]
    deltas = ["active_rate_change_7d", "vle_change_around_due"]
    spans = ["days_since_last_vle", "max_gap_between_active_days", "days_since_latest_required_due",
             "oldest_unsubmitted_due_age"]
    if not np.isfinite(additions.to_numpy()[additions.notna().to_numpy()]).all():
        raise ValueError("Có giá trị feature không hữu hạn.")
    for columns, low, high in [(rates, 0, 1), (deltas, -1, 1), (spans, 0, CUTOFF_DAY)]:
        for name in columns:
            if not additions[name].dropna().between(low, high).all():
                raise ValueError(f"Giá trị ngoài miền của {name}.")
    if additions.iloc[:len(tables["train"])].isna().all().any():
        raise ValueError("Có feature mới thiếu toàn bộ trên Train.")


def write_bundle(out, tables, contract, additions, base_hashes, raw_hashes):
    for folder in ("config", "src", "data", "metadata"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    base_spec = contract["feature_sets"]["F2"]
    contract["version"] = VERSION
    contract["feature_sets"] = {
        name: {"feature_set_legacy": None, "numeric": [*base_spec["numeric"], *columns],
               "binary": base_spec["binary"], "categorical": base_spec["categorical"]}
        for name, columns in (("F3", F3_COLUMNS), ("F4", F3_COLUMNS + F4_COLUMNS))
    }
    (out / "config" / "feature_sets.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
                                                      encoding="utf-8")
    shutil.copyfile(BASE / "src" / "pa2_preprocessing.py", out / "src" / "pa2_preprocessing.py")
    manifest, coverage, start = [], [], 0
    for split, original in tables.items():
        new_values = additions.iloc[start:start + len(original)].reset_index(drop=True)
        start += len(original)
        for feature, cols in (("F3", F3_COLUMNS), ("F4", F3_COLUMNS + F4_COLUMNS)):
            frame = pd.concat([original, new_values[cols]], axis=1)
            name = f"data/{feature}_{split}.csv"
            path = out / name
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            saved = read_text_table(path)
            if list(saved.columns) != [*original.columns, *cols] or not saved[original.columns].equals(original):
                raise ValueError(f"Cột hoặc giá trị kế thừa F2 đã thay đổi ở {name}.")
            pd.testing.assert_frame_equal(saved[cols].replace("", np.nan).astype(float), new_values[cols],
                                          check_dtype=False, atol=1e-12, rtol=1e-12)
            manifest.append({"file": name, "kind": "data", "package_version": VERSION,
                             "feature_set_new": feature, "split": split.capitalize(), "rows": len(saved),
                             "columns": len(saved.columns), "sha256": sha256(path),
                             "source_feature_sha256": base_hashes[f"data/F2_{split}.csv"],
                             "cutoff_day_inclusive": CUTOFF_DAY})
        for column in new_values:
            nonmissing = int(new_values[column].notna().sum())
            coverage.append({"split": split, "feature": column, "rows": len(original),
                             "nonmissing": nonmissing, "coverage_pct": 100 * nonmissing / len(original)})
    pd.DataFrame(manifest).to_csv(out / "metadata" / "data_manifest.csv", index=False)
    pd.DataFrame(coverage).to_csv(out / "metadata" / "feature_coverage.csv", index=False)
    provenance = {"build_sha256": sha256(Path(__file__)), "base_sha256": base_hashes, "raw_sha256": raw_hashes,
                  "cutoff_day_inclusive": CUTOFF_DAY, "inherited_values_match_f2": True,
                  "assessment_counts_match_f2": True}
    (out / "metadata" / "build_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def build(out, chunk_size):
    if out.exists():
        raise FileExistsError(f"Gói đã có tại {out}. Chọn --output-dir mới để dựng lại.")
    tables, contract, base_hashes = read_base()
    combined = pd.concat(tables.values(), ignore_index=True)
    if combined.duplicated(KEYS).any():
        raise ValueError("Khóa lượt học bị trùng giữa các split.")
    cohort = combined[KEYS].assign(id_student=combined.id_student.astype(int),
                                  registered_day=combined.date_registration.astype(int),
                                  row_id=np.arange(len(combined)))
    days = cohort.registered_day.to_numpy()
    if (days > CUTOFF_DAY).any():
        raise ValueError("Cohort chứa lượt đăng ký sau cửa sổ quan sát.")
    raw_hashes = {name: sha256(RAW / name) for name in RAW_NAMES}
    print(f"Đọc VLE đến ngày 27 cho {len(cohort):,} lượt học V1...", flush=True)
    active = activity_matrix(cohort, chunk_size)
    f3 = vle_features(active, days, combined.clicks_week_3.to_numpy(dtype=float),
                      combined.clicks_week_4.to_numpy(dtype=float))
    latest, oldest_missed = required_due_dates(cohort, combined)
    f4 = deadline_features(active, days, latest, oldest_missed, f3.active_rate_last_7d.to_numpy())
    additions = pd.concat([f3, f4], axis=1)
    validate_features(additions, tables)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".feature-build-", dir=out.parent) as temp:
        staged = Path(temp) / "bundle"
        write_bundle(staged, tables, contract, additions, base_hashes, raw_hashes)
        staged.rename(out)
    print(f"PASS F3 và F4 trên Train/Dev/Test, giữ đúng {len(cohort):,} lượt và toàn bộ cột F2: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=400_000)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.chunk_size <= 0 or any(output.is_relative_to(source) for source in (BASE, RAW)):
        parser.error("Dùng chunk-size dương và đặt đầu ra bên ngoài các gói nguồn.")
    try:
        build(output, args.chunk_size)
    except (OSError, ValueError, AssertionError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
