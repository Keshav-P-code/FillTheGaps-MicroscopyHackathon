"""Write results/split_manifest.csv (E01 protocol §2).

Group, session, split and frame order come from file names only. Quality flags
need pixels, so they are computed for dev frames only; calibration, test and
excluded (B) frames are recorded as 'not_checked' and their pixels are never read
here. The script asserts at the end that only dev files were loaded.

    sbatch hpc/run_py_cpu.slurm scripts/e01_make_manifest.py
"""
import csv
import sys

from ftg import data


def main():
    if data.MANIFEST.exists():
        print(f"{data.MANIFEST} exists; not overwriting. Delete it deliberately to rebuild.")
        sys.exit(0)
    files = data.list_image_files()
    rows = data.build_manifest_rows(files)
    assert len(rows) == 590, len(rows)
    # Write a provisional manifest so load_frame can apply the split guard.
    for r in rows:
        r.update(n_unique="", max_value_frac="", quality_flag="not_checked")
    dev = [r for r in rows if r["split"] == "dev"]
    for r in dev:
        img = data.load_frame(r["file"], rows, allowed=("dev",))
        r.update(data.quality_check(img))
    data.assert_only_dev_loaded(rows)

    cols = ["file", "group", "session", "split", "frame_order", "timestamp",
            "quality_flag", "n_unique", "max_value_frac"]
    data.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    order = {"dev": 0, "calibration": 1, "test": 2, "excluded": 3}
    rows.sort(key=lambda r: (order[r["split"]], r["session"], r["frame_order"]))
    with open(data.MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows({k: r[k] for k in cols} for r in rows)

    from collections import Counter
    print("split counts:", dict(Counter(r["split"] for r in rows)))
    print("session counts:", dict(Counter(r["session"] for r in rows)))
    excl = [r for r in dev if r["quality_flag"] != "ok"]
    print(f"dev frames checked: {len(dev)}; excluded by quality flag: {len(excl)}")
    for r in excl:
        print(f"  EXCLUDED {r['file']}: {r['quality_flag']} (n_unique={r['n_unique']}, "
              f"max_value_frac={r['max_value_frac']})")
    print(f"files loaded: {len(data.loaded_files())} (all dev)")


if __name__ == "__main__":
    main()
