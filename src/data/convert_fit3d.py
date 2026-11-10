import os
import json
import glob
import numpy as np
from tqdm import tqdm

# ---- CONFIG ----
EXCLUDE_WARMUPS = True   # set False to keep all 47 classes

def convert_dataset(raw_dir, info_path, output_dir):
    with open(info_path, "r") as f:
        info = json.load(f)

    # ---------- 1. Split ----------
    all_train = info["train_subj_names"]         # s03,s04,s05,s07,s08,s09,s10,s11
    test_subjs = info["test_subj_names"]         # s02,s12,s13
    train_subjs = all_train[:5]                  # s03,s04,s05,s07,s08
    val_subjs   = all_train[5:]                  # s09,s10,s11

    splits = {"train": train_subjs, "val": val_subjs, "test": test_subjs}
    subj_to_split = {s: k for k, v in splits.items() for s in v}
    print(f"Train: {train_subjs}\nVal:   {val_subjs}\nTest:  {test_subjs} (HOLD-OUT)")

    # ---------- 2. Build master class list ----------
    all_actions = sorted(info["subj_to_act"][all_train[0]])
    if EXCLUDE_WARMUPS:
        all_actions = [a for a in all_actions if not a.startswith("warmup_")]
    label_map = {a: i for i, a in enumerate(all_actions)}
    print(f"Using {len(all_actions)} classes.")

    # ---------- 3. Output dirs ----------
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    with open(os.path.join(output_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    # ---------- 4. Find all joints3d_25 JSONs ----------
    pattern = os.path.join(raw_dir, "**", "joints3d_25", "*.json")
    json_files = glob.glob(pattern, recursive=True)
    print(f"Found {len(json_files)} joints3d_25 JSON files.")

    skipped = 0
    counts = {"train": 0, "val": 0, "test": 0}

    for fp in tqdm(json_files, desc="Converting"):
        fp_norm = fp.replace("\\", "/")

        # --- subject ---
        subj_id = next((s for s in subj_to_split if f"/{s}/" in fp_norm), None)
        if subj_id is None:
            skipped += 1; continue
        split_name = subj_to_split[subj_id]

        # --- exercise (prefer filename, fall back to ancestor folder) ---
        exercise = os.path.splitext(os.path.basename(fp))[0]
        if exercise not in label_map:
            for d in (os.path.dirname(fp),
                      os.path.dirname(os.path.dirname(fp))):
                cand = os.path.basename(d)
                if cand in label_map:
                    exercise = cand; break
        if exercise not in label_map:
            skipped += 1; continue   # e.g. a warmup when EXCLUDE_WARMUPS=True

        try:
            with open(fp, "r") as f:
                joints_3d = np.array(json.load(f)["joints3d_25"], dtype=np.float32)

            assert joints_3d.ndim == 3 and joints_3d.shape[1] == 25 and joints_3d.shape[2] == 3, \
                f"bad shape {joints_3d.shape}"

            joints_2d = joints_3d[:, :, :2]         # (T, 25, 2)

            out_path = os.path.join(output_dir, split_name, f"{subj_id}_{exercise}.npy")
            np.save(out_path, joints_2d)
            counts[split_name] += 1

        except Exception as e:
            print(f"\n[ERROR] {fp}: {e}")
            skipped += 1

    print(f"\nDone. Skipped {skipped}.")
    for k, v in counts.items():
        print(f"  {k:5s}: {v} files")


if __name__ == "__main__":
    convert_dataset(
        raw_dir    = "data/raw/fit3d_train/",       # folder containing s03..s11
        info_path  = "data/raw/fit3d_info.json",
        output_dir = "data/processed/",
    )