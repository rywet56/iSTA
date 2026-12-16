"""Carry iSTA annotations over to a section whose segmentation mask was fixed.

    python transfer_labels.py OLD_ANNOTATED.pkl|.h5ad NEW_RAW.h5ad OUT.h5ad

The new section is first rotated and cut exactly like the old annotated one (the cut box is read
from the old object's four corner points; the rotation is the one whose mask lines up).
A new cell gets the labels of an old cell only if both cover exactly the same mask pixels and
have the same total counts.
Every other new cell (pieces split off, cells that lost or gained pixels) stays unlabelled and is
put in the layer "mask_fix" with the label "reannotate", so it can be found and annotated in the
app. Remove that layer in the app once it is done.
"""
import os
import sys
from copy import deepcopy as dc

import numpy as np

from iSTA import load_adata, write_ista_h5ad, prepare_data, rotate_data, cut_data

CHECK_LAYER, CHECK_LABEL, CHECK_COLOR = "mask_fix", "reannotate", "#ff00ff"


def pixel_sets(mask):
    """{cell ID: fingerprint of its pixel positions} for every ID > 0."""
    flat = mask.ravel()
    order = np.argsort(flat, kind="stable")
    ids, starts = np.unique(flat[order], return_index=True)
    ends = np.append(starts[1:], len(flat))
    return {int(i): hash(order[s:e].tobytes()) for i, s, e in zip(ids, starts, ends) if i > 0}


def rotate_and_cut_like(old, new_path):
    """Rotate and cut the new section the way the old one was, with the app's own functions."""
    corners = old.obs.loc[:3, ["x", "y"]]  # up-left, bottom-right, bottom-left, up-right
    x_min, x_max = corners["x"].min(), corners["x"].max()
    y_min, y_max = corners["y"].min(), corners["y"].max()
    old_mask = np.asarray(old.uns["spatial"]["staining_image_mask"])
    # some masks also hold shapes that never became cells; the fixed mask no longer has them
    old_cells = np.isin(old_mask, old.obs.loc[old.obs["cell_ID_mask"] > 0, "cell_ID_mask"].to_numpy())
    best = None
    for theta in (0, 90, 180, 270):
        cw, seg, df, adata, state, _, state_tmp = prepare_data(new_path)
        cw, seg, df = rotate_data(cw, seg, df, theta)
        adata.obs = df
        df, cw, seg, adata, _ = cut_data(df, cw, seg, adata, x_min, x_max, y_min, y_max, state, state_tmp)
        if seg.shape != old_mask.shape:
            continue
        agree = np.mean((seg > 0) == old_cells)
        print(f"rotation {theta}: cut mask agrees with old mask on {agree:.4%} of pixels")
        if best is None or agree > best[0]:
            adata.obs = df
            adata.uns["spatial"]["cell_wall_image"] = cw
            adata.uns["spatial"]["staining_image_mask"] = seg
            best = (agree, adata, seg, theta)
    if best is None or best[0] < 0.99:
        sys.exit("Could not line up the new section with the old one.")
    return best[1], best[2], best[3]


def empty_entry(df, track_id):
    return {"size": 5, "col": "blue", "visible": True, "x": df.loc[track_id, "x"], "y": df.loc[track_id, "y"],
            "point_id": df.loc[track_id, "point_id"], "anno_name": "", "anno_val": "",
            "annotated": False, "selected": False}


def main(old_path, new_path, out_path):
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists already; not overwriting it.")
    old = load_adata(old_path)
    old.obs.reset_index(drop=True, inplace=True)
    old_mask = np.asarray(old.uns["spatial"]["staining_image_mask"])
    new, new_mask, theta = rotate_and_cut_like(old, new_path)
    df = new.obs

    # new cell ID -> old cell ID, where the pixels are identical
    old_by_pixels = {fp: i for i, fp in pixel_sets(old_mask).items()}
    new_to_old = {i: old_by_pixels[fp] for i, fp in pixel_sets(new_mask).items() if fp in old_by_pixels}

    old_row = {int(c): r for r, c in enumerate(old.obs["cell_ID_mask"]) if c > 0}
    new_to_old_row = {}  # new row -> old row
    check_rows = []
    for r, c in enumerate(df["cell_ID_mask"]):
        if c <= 0:
            continue  # anchor / background rows
        o = new_to_old.get(int(c))
        # equal counts too: a piece outside the cut box may have been split off, which the mask cannot show
        if o is not None and o in old_row and df.at[r, "total_counts"] == old.obs.at[old_row[o], "total_counts"]:
            new_to_old_row[r] = old_row[o]
        else:
            check_rows.append(r)

    old_state, old_drop = old.uns["state_dic"], old.uns.get("drop_down_dic", {})
    empty = {t: empty_entry(df, t) for t in df["track_id"]}
    state = {"empty_anno_layer": dc(empty)}
    drop_down = {"empty_anno_layer": ["empty_annotation"]}
    summary = []
    for layer, cells in old_state.items():
        if layer == "empty_anno_layer":
            continue
        state[layer] = dc(empty)
        for r, o in new_to_old_row.items():
            entry = dict(cells[o])
            entry.update(x=empty[r]["x"], y=empty[r]["y"], point_id=empty[r]["point_id"], selected=False)
            state[layer][r] = entry
        drop_down[layer] = list(old_drop.get(layer, []))
        for prefix, blank in (("pname_", ""), ("pcol_", ""), ("psize_", 0)):
            col = prefix + layer
            if col in old.obs.columns:
                values = np.full(df.shape[0], blank, dtype=object)
                for r, o in new_to_old_row.items():
                    values[r] = old.obs.at[o, col]
                df[col] = values if prefix != "psize_" else values.astype(float)
        n_old = sum(e["annotated"] for e in cells.values())
        n_new = sum(e["annotated"] for e in state[layer].values())
        summary.append(f"  {layer}: {n_new} of {n_old} labelled cells carried over")

    # cells to re-annotate, as their own layer
    state[CHECK_LAYER] = dc(empty)
    for r in check_rows:
        state[CHECK_LAYER][r].update(anno_name=CHECK_LAYER, anno_val=CHECK_LABEL, annotated=True, col=CHECK_COLOR)
    drop_down[CHECK_LAYER] = [CHECK_LABEL]
    df["pname_" + CHECK_LAYER] = np.where(np.isin(np.arange(df.shape[0]), check_rows), CHECK_LABEL, "")
    df["pcol_" + CHECK_LAYER] = np.where(df["pname_" + CHECK_LAYER] == CHECK_LABEL, CHECK_COLOR, "")
    df["psize_" + CHECK_LAYER] = np.where(df["pname_" + CHECK_LAYER] == CHECK_LABEL, 5.0, 0.0)

    new.obs = df
    new.uns["state_dic"] = state
    new.uns["drop_down_dic"] = drop_down
    write_ista_h5ad(new, out_path)

    n_cells = int((df["cell_ID_mask"] > 0).sum())
    lost = sorted(set(old_row) - set(new_to_old.values()))
    print(f"Rotation used: {theta} degrees; cut box x {old.obs.loc[:3,'x'].min()}..{old.obs.loc[:3,'x'].max()}, "
          f"y {old.obs.loc[:3,'y'].min()}..{old.obs.loc[:3,'y'].max()}")
    print(f"New cells: {n_cells}; labels carried over: {len(new_to_old_row)}; to re-annotate: {len(check_rows)}")
    print(f"Old cells with no identical new cell: {len(lost)}")
    print("\n".join(summary))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
