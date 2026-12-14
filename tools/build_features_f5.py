"""Extend the fixed V1 F4 cohort with four cutoff-28 VLE features."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
F4_PROJECT = HERE.parent / "FEATURES_F3_F4"
F4_DATA = F4_PROJECT / "outputs"
OUTPUT = HERE / "outputs"
VERSION = "BML-V1-F5-day28-v1.0.0"
sys.path.insert(0, str(F4_PROJECT))
from build_features import CUTOFF_DAY, KEYS, RAW, SPLITS, read_text_table, sha256


FEATURES = ["practice_active_rate_last14", "practice_active_rate_change_7d",
            "days_since_last_forum", "new_site_share_last7"]
SITE_KEYS = KEYS[:2] + ["id_site"]
PRACTICE_TYPES = {"quiz", "externalquiz"}
LAST_WEEK_START = 21
LAST_14_START = 14


def read_f4():
    manifest = read_text_table(F4_DATA / "metadata" / "data_manifest.csv").set_index("file")
    contract_path = F4_DATA / "config" / "feature_sets.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if (not manifest.index.is_unique or contract["cutoff_day_inclusive"] != CUTOFF_DAY
            or contract["keys"] != KEYS):
        raise ValueError("Manifest hoặc contract F4 khác giao thức cutoff 28.")
    tables, hashes = {}, {"config/feature_sets.json": sha256(contract_path),
                          "src/pa2_preprocessing.py": sha256(F4_DATA / "src" / "pa2_preprocessing.py")}
    for split, (count, periods) in SPLITS.items():
        name = f"data/F4_{split}.csv"
        entry = manifest.loc[name]
        path = F4_DATA / name
        digest = sha256(path)
        if (entry.sha256 != digest or entry.cutoff_day_inclusive != str(CUTOFF_DAY)
                or entry.split != split.capitalize() or int(entry.rows) != count):
            raise ValueError(f"Dữ liệu nguồn F4 khác manifest tại {path}.")
        frame = read_text_table(path)
        if (frame.shape != (count, int(entry.columns)) or set(frame.code_presentation) != periods
                or not frame.dataset_split.eq(split.capitalize()).all() or frame[KEYS].eq("").any().any()
                or frame.duplicated(KEYS).any() or set(FEATURES) & set(frame.columns)):
            raise ValueError(f"Số lượt, khóa hoặc cột của F4 không hợp lệ tại {path}.")
        tables[split], hashes[name] = frame, digest
    return tables, contract, hashes


def scan_logs(cohort, chunksize):
    sites = pd.read_csv(RAW / "vle.csv", usecols=SITE_KEYS + ["activity_type"], encoding="utf-8-sig")
    if sites.duplicated(SITE_KEYS).any() or sites.activity_type.isna().any():
        raise ValueError("Danh mục VLE có khóa lặp hoặc thiếu loại hoạt động.")
    practice = np.zeros((len(cohort), CUTOFF_DAY + 1 - LAST_14_START), dtype=bool)
    last_forum = np.full(len(cohort), -1, dtype=np.int16)
    visits = []
    for chunk in pd.read_csv(RAW / "studentVle.csv", usecols=KEYS + ["id_site", "date", "sum_click"],
                             chunksize=chunksize, na_values="?", encoding="utf-8-sig"):
        rows = chunk.loc[chunk.date.between(0, CUTOFF_DAY) & chunk.sum_click.gt(0)]
        rows = rows.merge(cohort, on=KEYS, validate="many_to_one")
        rows = rows.loc[rows.date.ge(rows.registered_day)]
        rows = rows.merge(sites, on=SITE_KEYS, how="left", validate="many_to_one")
        if rows.activity_type.isna().any():
            raise ValueError("Có log VLE hợp lệ chưa ánh xạ được loại tài nguyên.")
        quizzes = rows.loc[rows.activity_type.isin(PRACTICE_TYPES) & rows.date.ge(LAST_14_START)]
        practice[quizzes.row_id.to_numpy(dtype=int), quizzes.date.to_numpy(dtype=int) - LAST_14_START] = True
        forum = rows.loc[rows.activity_type.eq("forumng")]
        np.maximum.at(last_forum, forum.row_id.to_numpy(dtype=int), forum.date.to_numpy(dtype=int))
        if not rows.empty:
            visits.append(rows.groupby(["row_id", "id_site"], sort=False).date.agg(first="min", last="max"))
    if not visits:
        raise ValueError("Không có log VLE dương trong cửa sổ quan sát của cohort F4.")
    # Merge per-chunk site histories, including sites whose visits span two chunks.
    sites_seen = pd.concat(visits).groupby(level=[0, 1], sort=False).agg(first=("first", "min"), last=("last", "max"))
    recent_sites = sites_seen.loc[sites_seen["last"].ge(LAST_WEEK_START)]
    denominator = recent_sites.groupby(level="row_id").size()
    numerator = recent_sites["first"].ge(LAST_WEEK_START).groupby(level="row_id").sum()
    novelty = (numerator / denominator).reindex(pd.RangeIndex(len(cohort))).to_numpy()
    return practice, last_forum, novelty


def feature_values(cohort, practice, last_forum, novelty):
    registered = cohort.registered_day.to_numpy(dtype=int)
    recent_days = CUTOFF_DAY + 1 - np.maximum(registered, LAST_14_START)
    eligible_both_weeks = registered <= LAST_14_START
    change = (practice[:, 7:].sum(axis=1) - practice[:, :7].sum(axis=1)) / 7
    values = pd.DataFrame({
        "practice_active_rate_last14": practice.sum(axis=1) / recent_days,
        "practice_active_rate_change_7d": np.where(eligible_both_weeks, change, np.nan),
        "days_since_last_forum": np.where(last_forum >= 0, CUTOFF_DAY - last_forum, np.nan),
        "new_site_share_last7": novelty,
    })
    for column, low, high in zip(FEATURES, [0, -1, 0, 0], [1, 1, CUTOFF_DAY, 1]):
        present = values[column].dropna()
        if not np.isfinite(present).all() or not present.between(low, high).all():
            raise ValueError(f"Giá trị {column} ngoài miền hợp lệ.")
    if values.iloc[:SPLITS["train"][0]].isna().all().any():
        raise ValueError("Có feature mới không có giá trị trên Train.")
    return values


def write_bundle(folder, tables, contract, base_hashes, raw_hashes, values):
    for name in ("config", "data", "metadata", "src"):
        (folder / name).mkdir(parents=True)
    source = contract["feature_sets"]["F4"]
    contract["version"] = VERSION
    contract["feature_sets"] = {"F5": {**source, "feature_set_legacy": None,
                                      "numeric": [*source["numeric"], *FEATURES]}}
    (folder / "config" / "feature_sets.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n",
                                                         encoding="utf-8")
    shutil.copyfile(F4_DATA / "src" / "pa2_preprocessing.py", folder / "src" / "pa2_preprocessing.py")
    entries, coverage, offset = [], [], 0
    for split, frame in tables.items():
        extension = values.iloc[offset:offset + len(frame)].reset_index(drop=True)
        offset += len(frame)
        name = f"data/F5_{split}.csv"
        path = folder / name
        pd.concat([frame, extension], axis=1).to_csv(path, index=False, encoding="utf-8-sig")
        saved = read_text_table(path)
        if list(saved.columns) != [*frame.columns, *FEATURES] or not saved[frame.columns].equals(frame):
            raise ValueError(f"Giá trị F4 bị thay đổi sau khi ghép ở {name}.")
        pd.testing.assert_frame_equal(saved[FEATURES].replace("", np.nan).astype(float), extension,
                                      check_dtype=False, rtol=1e-12, atol=1e-12)
        entries.append({"file": name, "kind": "data", "package_version": VERSION, "feature_set_new": "F5",
                        "split": split.capitalize(), "rows": len(saved), "columns": len(saved.columns),
                        "sha256": sha256(path), "source_feature_sha256": base_hashes[f"data/F4_{split}.csv"],
                        "cutoff_day_inclusive": CUTOFF_DAY})
        for column in FEATURES:
            nonmissing = int(extension[column].notna().sum())
            coverage.append({"split": split, "feature": column, "rows": len(frame),
                             "nonmissing": nonmissing, "coverage_pct": nonmissing / len(frame) * 100})
    pd.DataFrame(entries).to_csv(folder / "metadata" / "data_manifest.csv", index=False)
    pd.DataFrame(coverage).to_csv(folder / "metadata" / "feature_coverage.csv", index=False)
    provenance = {"build_sha256": sha256(Path(__file__)), "base_f4_sha256": base_hashes, "raw_sha256": raw_hashes,
                  "observed_days": [0, CUTOFF_DAY], "require_log_on_or_after_registration": True,
                  "feature_inputs": [*KEYS, "date_registration", "date", "id_site", "sum_click", "activity_type"],
                  "inherited_values_match_f4": True}
    (folder / "metadata" / "build_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def build(output, chunksize):
    if output.exists():
        raise FileExistsError(f"Gói F5 đã có tại {output}. Dùng --output-dir mới để dựng lại.")
    tables, contract, hashes = read_f4()
    # Outcome columns stay in their original tables, outside the feature calculation.
    cohort = pd.concat([frame[KEYS + ["date_registration"]] for frame in tables.values()], ignore_index=True)
    cohort = cohort.assign(id_student=cohort.id_student.astype(int),
                           registered_day=cohort.date_registration.astype(int), row_id=np.arange(len(cohort)))
    cohort = cohort.drop(columns="date_registration")
    if cohort.duplicated(KEYS).any() or cohort.registered_day.gt(CUTOFF_DAY).any():
        raise ValueError("Cohort trùng khóa hoặc có đăng ký sau ngày 27.")
    raw_hashes = {name: sha256(RAW / name) for name in ("studentVle.csv", "vle.csv")}
    print(f"Tính F5 từ log VLE ngày 0–27 cho {len(cohort):,} lượt...", flush=True)
    observed = scan_logs(cohort, chunksize)
    values = feature_values(cohort, *observed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".f5-build-", dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        write_bundle(staged, tables, contract, hashes, raw_hashes, values)
        staged.rename(output)
    print(f"PASS F5 giữ đủ {len(cohort):,} lượt và toàn bộ cột F4: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--chunk-size", type=int, default=400_000)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.chunk_size <= 0 or any(output.is_relative_to(source) for source in (F4_DATA, RAW)):
        parser.error("Dùng chunk-size dương và đặt đầu ra bên ngoài gói dữ liệu nguồn.")
    try:
        build(output, args.chunk_size)
    except (OSError, ValueError, AssertionError) as error:
        parser.exit(1, f"F5 BUILD FAIL: {error}\n")
