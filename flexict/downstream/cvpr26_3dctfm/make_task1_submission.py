"""Convert a folder of per-disease LP prediction outputs into the Task 1
"Direct Classification Results" submission file (and optional zip).

Mirrors the official format produced by
`external/CVPR26-3DCTFMCompetition/cvpr26_organize_eval_metrics_and_predictions.py`:
each `<root>/<disease>/<results-subdir>/<pred-csv>` is loaded, tagged with a
`disease_name` column, trimmed to `filename,label,prediction,logit_class_*,
prob_class_*,disease_name`, and concatenated into one `predictions.csv`.

Example:
    python downstream/cvpr26_3dctfm/make_task1_submission.py \
        --root outputs/cvpr26_task1_flexictvlm \
        --zip
"""

import argparse
import os
import sys
import zipfile

import pandas as pd


def find_pred_csv(disease_dir, results_subdirs, pred_csv_name):
    """Return the first existing prediction CSV across candidate subdirs."""
    for sub in results_subdirs:
        path = os.path.join(disease_dir, sub, pred_csv_name)
        if os.path.exists(path):
            return path
    return None


# Source ordering matches the organizer reference: AMOS diseases (alphabetical)
# first, then COVID-CT (`covid`), then LUNA25 (`lung_nodule_malignancy`). The
# scorer may pair rows to labels positionally, so block order must match.
def source_rank(filename):
    fn = str(filename)
    if fn.startswith("amos_"):
        return 0
    if fn.startswith("patient"):
        return 1  # COVID-CT
    return 2  # LUNA25 long-UID ids


def build_predictions(root, results_subdirs, pred_csv_name):
    diseases = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]

    by_disease, summary, missing = {}, [], []
    for dz in diseases:
        csv_path = find_pred_csv(os.path.join(root, dz), results_subdirs, pred_csv_name)
        if csv_path is None:
            missing.append(dz)
            continue

        df = pd.read_csv(csv_path)
        df["disease_name"] = dz

        logit_cols = sorted(
            (c for c in df.columns if c.startswith("logit_class_")),
            key=lambda x: int(x.split("_")[-1]),
        )
        prob_cols = sorted(
            (c for c in df.columns if c.startswith("prob_class_")),
            key=lambda x: int(x.split("_")[-1]),
        )
        # The submission format (see baseline_predictions.csv) omits ground-truth
        # `label`; the scorer joins its own labels on filename + disease_name.
        keep = ["filename", "prediction"] + logit_cols + prob_cols + ["disease_name"]
        by_disease[dz] = df[keep]
        summary.append((dz, len(df), len(logit_cols)))

    if not by_disease:
        raise SystemExit(f"No prediction CSVs found under {root}")

    # order disease blocks by (source, name) to match the organizer reference
    ordered = sorted(
        by_disease,
        key=lambda dz: (source_rank(by_disease[dz]["filename"].iloc[0]), dz),
    )
    summary = sorted(summary, key=lambda s: (source_rank(by_disease[s[0]]["filename"].iloc[0]), s[0]))
    df_all = pd.concat([by_disease[dz] for dz in ordered], ignore_index=True)
    return df_all, summary, missing


def reorder_to_reference(df_all, ref_path):
    """Reorder df_all to match a reference CSV's (disease_name, filename) sequence."""
    ref = pd.read_csv(ref_path)
    ref_keys = list(zip(ref["disease_name"].astype(str), ref["filename"].astype(str)))
    mine_keys = set(zip(df_all["disease_name"].astype(str), df_all["filename"].astype(str)))
    if set(ref_keys) != mine_keys:
        only_ref = [k for k in ref_keys if k not in mine_keys]
        only_mine = mine_keys - set(ref_keys)
        raise SystemExit(
            "Cannot match --order-ref: key sets differ.\n"
            f"  in ref not mine ({len(only_ref)}): {only_ref[:5]}\n"
            f"  in mine not ref ({len(only_mine)}): {list(only_mine)[:5]}"
        )
    order = {k: i for i, k in enumerate(ref_keys)}
    keys = list(zip(df_all["disease_name"].astype(str), df_all["filename"].astype(str)))
    df_all = df_all.assign(_ord=[order[k] for k in keys])
    return df_all.sort_values("_ord").drop(columns="_ord").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--root",
        required=True,
        help="Folder containing one subdirectory per disease (e.g. outputs/cvpr26_task1_flexictvlm).",
    )
    ap.add_argument(
        "--results-subdir",
        nargs="+",
        default=["results_noprune", "results"],
        help="Candidate per-disease subdir(s) holding the prediction CSV, tried in order.",
    )
    ap.add_argument(
        "--pred-csv-name",
        default="val_per_sample_predictions.csv",
        help="Name of the per-sample predictions CSV inside each disease's results subdir.",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output CSV path (default: <root>/prediction.csv).",
    )
    ap.add_argument(
        "--zip",
        action="store_true",
        help="Also write a zip (csv stored at the zip root) next to the CSV.",
    )
    ap.add_argument(
        "--zip-name",
        default=None,
        help="Zip filename (default: <csv stem>.zip beside the CSV).",
    )
    ap.add_argument(
        "--order-ref",
        default=None,
        help="Reference CSV to match row order exactly by (disease_name, filename).",
    )
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        raise SystemExit(f"--root is not a directory: {args.root}")

    # The Codabench scorer expects the file inside the zip to be named exactly
    # `prediction.csv` (singular) -- a wrong name yields an empty scoring result.
    out_csv = args.out or os.path.join(args.root, "prediction.csv")

    df_all, summary, missing = build_predictions(
        args.root, args.results_subdir, args.pred_csv_name
    )

    if args.order_ref:
        df_all = reorder_to_reference(df_all, args.order_ref)
        print(f"Reordered rows to match {args.order_ref}")

    # Fail loudly on missing core fields; absent logit/prob columns become NaN
    # across diseases with differing class counts, matching the official concat.
    bad = df_all[["filename", "prediction"]].isna().any().any()

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    df_all.to_csv(out_csv, index=False)

    print("Per-disease (name, n_samples, n_classes):")
    for name, n, k in summary:
        print(f"  {name:<24} {n:>5}  {k}")
    if missing:
        print(f"\n[WARN] No prediction CSV for: {', '.join(missing)}")
    print(f"\nDiseases : {len(summary)}")
    print(f"Samples  : {len(df_all)}")
    print(f"Columns  : {list(df_all.columns)}")
    print(f"NaN in label/prediction: {bad}")
    print(f"CSV -> {out_csv}")

    if args.zip:
        if args.zip_name:
            # a bare filename lands beside the CSV; a path is used as given
            zip_path = args.zip_name
            if os.path.dirname(zip_path) == "":
                zip_path = os.path.join(os.path.dirname(os.path.abspath(out_csv)), zip_path)
        else:
            zip_path = os.path.splitext(out_csv)[0] + ".zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(out_csv, arcname="prediction.csv")
        print(f"ZIP -> {zip_path} ({os.path.getsize(zip_path)} bytes)")

    if bad:
        print("\n[ERROR] NaN found in label/prediction columns.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
