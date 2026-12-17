"""One-time cleanup of the labels in the <section>_stitched_segmented_corrected_anno.h5ad files.

    python clean_labels.py DATA_DIR BACKUP_DIR            only report what would change
    python clean_labels.py DATA_DIR BACKUP_DIR --write    back up, then change the files

Order (the corrections look for the old names, so renaming comes last):
1. R5_S2: flower and organ labels are swapped in the app's annotations; put them right.
   Names the app already changed on an earlier save (R1_S1, R1_S2, R2_S1) go back to the old ones.
2. Corrections from Basic_Processing.Rmd, block "# correct annotations".
   Cells waiting for re-annotation (layer mask_fix) stay empty.
3. Unclear labels are removed: impossible flower/organ pairs, the flowers F_1 and F_1_5 of R2_S3,
   the flower of R1_S1 cells that changed from stem to f_7 since the first annotation, and
   organ names in the layer annotation (layer_id), which holds L1, L2, L3, bgr and blank.
4. Clean names: stem -> Stem, f_<n> -> FM_<n> with the number kept, IM stays.
The app's annotations and the exported pname_/pcol_/psize_ columns then say the same.

DATA_DIR/label_cleanup_log.csv lists every changed label, label_cleanup_names.csv the old and new names.
Running it on a file that is already clean is refused, because the old names are gone.
"""
import os
import re
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from iSTA import export_for_r, load_adata, write_ista_h5ad

F, O, L = "flower_id", "organ_domain_id", "layer_id"
ORGANS = {"IM", "inner_layer", "outer_layer", "pith", "sepal", "stamen_carpel"}
DONE_KEY = "ista_labels_cleaned"

# names the app gave on an earlier save -> name in the original annotation
APP_RENAMED = {
    "R1_S1": {"FM_1": "f_5", "FM_2": "f_2", "FM_3": "f_7", "FM_4": "f_3", "FM_5": "f_4", "FM_6": "f_12", "FM_7": "f_10",
              "f2": "f_2", "f3": "f_3", "f4": "f_4", "10": "f_10"},  # spelling in the app differed from the export
    "R1_S2": {"FM_1": "f_6", "FM_2": "f_8", "FM_3": "f_1"},
    "R2_S1": {"FM_1": "f_12", "FM_2": "f_1", "FM_3": "f_3"},
}


def labels_of(state, layer, n):
    return np.array([state[layer][i]["anno_val"] if state[layer][i]["annotated"] else "" for i in range(n)], dtype=object)


def clean(section, obs, state, first=None):
    """Change obs and state in place. `first` is the obs table of the first R1_S1 annotation.
    Returns (log rows, {old name: new name})."""
    n = len(obs)
    real = obs["cell_ID_mask"].to_numpy() > 0  # the first four rows are image corners
    x = obs["x"].to_numpy(dtype=float)
    waiting = np.zeros(n, bool)
    if "mask_fix" in state:
        waiting = np.array([state["mask_fix"][i]["annotated"] for i in range(n)])
    log = []

    if section == "R5_S2" and ORGANS & (set(labels_of(state, F, n)) - {"IM"}):
        state[F], state[O] = state[O], state[F]
        log.append((-1, "both", "flower and organ swapped in the app", "put right", "swapped layers"))

    lab = {F: labels_of(state, F, n), O: labels_of(state, O, n)}
    back = dict(APP_RENAMED.get(section, {}), Stem="stem")
    lab[F] = np.array([back.get(v, v) for v in lab[F]], dtype=object)

    def put(layer, sel, new, why):
        for i in np.flatnonzero(sel & real & (lab[layer] != new)):
            log.append((i, layer, lab[layer][i], new, why))
            lab[layer][i] = new

    # ---- corrections from the R script
    r = "R script"
    for old, new in (("inner_layer ", "inner_layer"), ("inner_stem", "inner_layer"), ("outer_stem", "outer_layer"),
                     ("pith ", "pith"), ("stamen_carpels", "stamen_carpel")):
        put(O, lab[O] == old, new, r)
    put(F, lab[F] == "primary_stem", "stem", r)
    if section == "R2_S2":
        put(O, lab[O] == "f_1", "stamen_carpel", r)
        put(O, lab[O] == "green ", "sepal", r)
        put(O, (lab[O] == "sepal") & (x < -1000), "stamen_carpel", r)
    if section == "R5_S2":
        put(O, (lab[O] == "") & ~waiting, "inner_layer", r)
        put(O, lab[F] == "IM", "IM", r)
    if section == "R2_S3":
        put(F, lab[O] == "IM", "IM", r)
    if section == "R3_S2":
        put(O, (lab[F] == "stem") & (lab[O] == "IM"), "pith", r)

    # ---- unclear labels are removed
    flower, organ = lab[F], lab[O]
    both = (flower != "") & (organ != "")
    wrong = both & ((flower == "IM") != (organ == "IM"))
    wrong |= both & (organ == "pith") & (flower != "stem")
    wrong |= both & (flower == "stem") & np.isin(organ, ["sepal", "stamen_carpel"])
    if section == "R2_S2":
        wrong |= (flower == "f_1") & (organ == "outer_layer")  # one cell; all others are stamen_carpel
    put(F, wrong, "", "flower and organ do not fit together")
    put(O, wrong, "", "flower and organ do not fit together")
    if section == "R2_S3":
        put(F, np.isin(lab[F], ["F_1", "F_1_5"]), "", "unclear flower name")
    if section == "R1_S1":
        if first is None:
            raise SystemExit("R1_S1 needs its first annotation to compare with.")
        first = first[first["cell_ID_mask"] > 0]
        dist, at = cKDTree(first[["x", "y"]].to_numpy(float)).query(obs[["x", "y"]].to_numpy(float))
        same = (dist < 0.5) & (first["total_counts"].to_numpy()[at] == obs["total_counts"].to_numpy())
        was = first["pname_" + F].astype(str).to_numpy()[at]
        put(F, same & (was == "stem") & (lab[F] == "f_7"), "", "changed from stem to f_7 without explanation")

    if L in state:
        lab[L] = labels_of(state, L, n)
        put(L, np.isin(lab[L], list(ORGANS)), "", "organ name in the layer annotation")
        if set(lab[L]) - {"", "L1", "L2", "L3", "bgr", "blank"}:
            raise SystemExit(f"{section}: unknown layer names {set(lab[L])}")

    # ---- clean names
    names = {}
    for old in sorted(set(lab[F]) - {""}):
        m = re.fullmatch(r"f_(\d+(?:\.\d+)?)", old)
        new = {"stem": "Stem", "IM": "IM"}.get(old) or (m and "FM_" + m.group(1))
        if not new:
            raise SystemExit(f"{section}: unknown flower name {old!r}")
        names[old] = new
    lab[F] = np.array([names.get(v, "") for v in lab[F]], dtype=object)
    if set(lab[O]) - ORGANS - {""}:
        raise SystemExit(f"{section}: unknown organ names {set(lab[O]) - ORGANS}")

    # ---- write both places
    for layer in lab:
        cells = state[layer]
        color = {}
        for i in range(n):
            if lab[layer][i] and cells[i]["annotated"]:
                color.setdefault(lab[layer][i], Counter())[cells[i]["col"]] += 1
        color = {value: c.most_common(1)[0][0] for value, c in color.items()}
        for i in range(n):
            value = lab[layer][i]
            if value:
                cells[i].update(anno_name=layer, anno_val=value, annotated=True, col=color.get(value, "#808080"))
            else:
                cells[i].update(anno_name="", anno_val="", annotated=False, col="blue", size=5)
        obs["pname_" + layer] = lab[layer]
        obs["pcol_" + layer] = [cells[i]["col"] if lab[layer][i] else "" for i in range(n)]
        obs["psize_" + layer] = [float(cells[i]["size"]) if lab[layer][i] else 0.0 for i in range(n)]
    return log, names


def main(data_dir, backup_dir, write):
    all_log, all_names = [], []
    for section in sorted(d for d in os.listdir(data_dir) if re.fullmatch(r"R\d+_S\d+", d)):
        folder = os.path.join(data_dir, section)
        path = os.path.join(folder, f"{section}_stitched_segmented_corrected_anno.h5ad")
        adata = load_adata(path)
        if DONE_KEY in adata.uns:
            raise SystemExit(f"{path} is already cleaned.")
        adata.obs = adata.obs.reset_index(drop=True)
        obs, state = adata.obs, adata.uns["state_dic"]
        first = None
        if section == "R1_S1":
            first = load_first(os.path.join(folder, f"{section}_stitched_segmented_corrected_anno.pkl copy"))
        log, names = clean(section, obs, state, first)
        drop = adata.uns["drop_down_dic"]
        for layer in [k for k in (F, O, L) if k in state]:
            drop[layer] = sorted(set(obs["pname_" + layer]) - {""})
        adata.uns[DONE_KEY] = "clean_labels.py"
        for i, layer, old, new, why in log:
            cell = obs.loc[i] if i >= 0 else {"cell_ID_mask": "all", "x": "", "y": ""}
            all_log.append((section, i if i >= 0 else "all", cell["cell_ID_mask"], cell["x"], cell["y"], layer, old, new, why))
        all_names += [(section, old, new) for old, new in names.items()]
        print(section, dict(Counter((l, o, v, w) for _, l, o, v, w in log)), names, flush=True)
        if write:
            os.makedirs(backup_dir, exist_ok=True)
            backup = os.path.join(backup_dir, os.path.basename(path))
            if os.path.exists(backup):
                raise SystemExit(f"{backup} exists already; not overwriting it.")
            shutil.copy2(path, backup)
            write_ista_h5ad(adata, path + ".tmp")
            os.replace(path + ".tmp", path)
            export_for_r(adata, folder, section)
    if write:
        pd.DataFrame(all_log, columns=["section", "row_index", "cell_ID_mask", "x", "y", "layer", "old", "new", "reason"]
                     ).to_csv(os.path.join(data_dir, "label_cleanup_log.csv"), index=False)
        pd.DataFrame(all_names, columns=["section", "old", "new"]
                     ).to_csv(os.path.join(data_dir, "label_cleanup_names.csv"), index=False)


def load_first(path):
    import pickle
    with open(path, "rb") as stream:
        return pickle.load(stream).obs.reset_index(drop=True)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[3:] not in ([], ["--write"]):
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], len(sys.argv) == 4)
