import os, json, glob
from collections import defaultdict

with open("data/raw/fit3d_info.json") as f:
    info = json.load(f)

# ---- expected splits (must match convert_fit3d.py) ----
all_train  = info["train_subj_names"]        # s03..s11
test_subjs = info["test_subj_names"]         # s02,s12,s13
train_subjs = all_train[:5]                  # s03,s04,s05,s07,s08
val_subjs   = all_train[5:]                  # s09,s10,s11

subj_to_split = {s: "train" for s in train_subjs}
subj_to_split.update({s: "val" for s in val_subjs})
subj_to_split.update({s: "test" for s in test_subjs})

RAW_DIRS = {
    "train_src": "data/raw/fit3d_train",
    "test_src":  "data/raw/fit3d_test",
}

# ---- index every joints3d_25 JSON we can find ----
found = defaultdict(set)          # subj_id -> set(exercises)
for src_name, raw in RAW_DIRS.items():
    if not os.path.isdir(raw):
        print(f"[WARN] missing dir: {raw}")
        continue
    hits = glob.glob(f"{raw}/**/joints3d_25/*.json", recursive=True)
    print(f"[{src_name:9s}] {len(hits):4d} joints3d_25 JSONs under {raw}")
    for fp in hits:
        fp_norm = fp.replace("\\", "/")
        subj = next((s for s in subj_to_split if f"/{s}/" in fp_norm), None)
        if subj is None:
            continue
        exercise = os.path.splitext(os.path.basename(fp))[0]
        found[subj].add(exercise)

# ---- per-subject expected vs found ----
print("\nPer-subject coverage:")
print(f"  {'subj':5s} {'split':6s} {'expected':>8s} {'found':>6s} {'missing':>8s}")
missing_report = defaultdict(list)
total_missing = 0
for subj in sorted(subj_to_split, key=lambda s: subj_to_split[s] + s):
    expected = set(info["subj_to_act"][subj])
    got = found.get(subj, set())
    miss = expected - got
    total_missing += len(miss)
    missing_report[subj] = sorted(miss)
    status = "OK" if not miss else f"!! {len(miss)}"
    print(f"  {subj:5s} {subj_to_split[subj]:6s} {len(expected):>8d} {len(got):>6d} {status:>8s}")

# ---- cross-check: train subjects should NOT appear in fit3d_test, and vice versa ----
print("\nCross-folder sanity:")
for src_name, raw in RAW_DIRS.items():
    if not os.path.isdir(raw):
        continue
    hits = glob.glob(f"{raw}/**/joints3d_25/*.json", recursive=True)
    subjs = set()
    for fp in hits:
        fp_norm = fp.replace("\\", "/")
        for s in subj_to_split:
            if f"/{s}/" in fp_norm:
                subjs.add(s)
    print(f"  {src_name:9s} contains subjects: {sorted(subjs)}")

# ---- verdict ----
print(f"\nTOTAL MISSING: {total_missing}")
if total_missing == 0:
    print(" Everything is in place. Safe to run convert_fit3d.py.")
else:
    print(" Something is actually missing. See per-subject breakdown above.")
    for subj, miss in missing_report.items():
        if miss:
            print(f"  {subj}: missing {len(miss)} -> {miss[:5]}{' ...' if len(miss)>5 else ''}")