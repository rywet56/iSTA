
from dash import Dash, dcc, html, Input, Output, State, ctx, ALL, Patch, no_update
from dash.exceptions import PreventUpdate
from collections import Counter
import json
import re
import base64
import io
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from PIL import Image
import anndata as ad
import scanpy as sc
import pickle
import h5py
import os
from copy import deepcopy as dc
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from scipy.ndimage import binary_dilation
import time  # for hover brush throttle

# --- Button style helpers ---
BTN_ACTIVE  = {"backgroundColor": "#ff8c00", "color": "white", "border": "1px solid #d97706"}
BTN_INACTIVE = {"backgroundColor": "#e5e7eb", "color": "#111", "border": "1px solid #c5c9cf"}
IMPORT_IDLE = {"backgroundColor": "#2563eb", "color": "white", "border": "1px solid #1d4ed8"}
IMPORT_BUSY = {"backgroundColor": "#1e3a8a", "color": "white", "border": "1px solid #1e3a8a"}
PLOT_IDLE = {"backgroundColor": "#f97316", "color": "white", "border": "1px solid #ea580c"}
PLOT_BUSY = {"backgroundColor": "#c2410c", "color": "white", "border": "1px solid #9a3412"}
IO_STATUS_ON = {"display": "flex", "alignItems": "center", "gap": "8px", "marginTop": "8px", "fontSize": "14px"}
IO_STATUS_OFF = {"display": "none"}
TAB_ACTIVE = {
    "backgroundColor": "#ff8c00", "color": "white", "border": "1px solid #d97706",
    "borderRadius": "6px 6px 0 0", "padding": "0 28px", "margin": "0 3px",
    "height": "46px", "fontSize": "15px",
}
TAB_INACTIVE = {
    "backgroundColor": "#e5e7eb", "color": "#111", "border": "1px solid #c5c9cf",
    "borderRadius": "6px 6px 0 0", "padding": "0 28px", "margin": "0 3px",
    "height": "46px", "fontSize": "15px",
}
PANEL_SHOW = {"display": "block"}
PANEL_HIDE = {"display": "none"}
TOOLBAR_SHOW = {"display": "flex"}
# Read-write tab: menus on top, plots below. Other tabs: menus in a column left of the plots.
MAIN_SIDE = {"display": "flex", "alignItems": "stretch", "width": "100%"}
MAIN_STACK = {**MAIN_SIDE, "flexDirection": "column"}
MENU_SIDE = {"flex": "0 0 400px", "minWidth": "0", "paddingRight": "16px", "maxHeight": "88vh", "overflowY": "auto"}
MENU_TOP = {"flex": "0 0 auto", "minWidth": "0", "paddingBottom": "12px"}
CUT_INPUT = {"width": "100%", "boxSizing": "border-box", "marginBottom": "0"}
VIEW_SHOW = {"flex": "1 1 50%", "minWidth": "0"}
VIEW_HIDE = {"display": "none"}

# Display labels are what the dropdown shows. The key is written into columns as pname_<key>.
ANNO_LAYERS = {
    "flower_id": {
        "label": "Flower ID",
        "values": ["IM", "Stem"] + [f"FM_{i}" for i in range(1, 9)],
    },
    "organ_domain_id": {
        "label": "Organ domain",
        "values": ["IM", "inner_layer", "outer_layer", "pith", "sepal", "stamen_carpel"],
    },
    "layer_id": {
        "label": "Layer",
        "values": ["blank", "bgr", "L1", "L2", "L3"],
    },
    "cell_type_layer": {
        "label": "Cell type",
        "values": [
            "blank", "central_pedicel_cell", "FM1_stem_cell", "FM2_stem_cell",
            "IM_stem_cell", "pith_cell",
        ],
    },
}
BUILTIN_LAYERS = set(ANNO_LAYERS)
BUILTIN_VALUES = {key: set(spec["values"]) for key, spec in ANNO_LAYERS.items()}

# Label colors: taken from existing annotations on import, otherwise from this palette.
LABEL_PALETTE = [
    "#f58231", "#3cb44b", "#ffe119", "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    "#008080", "#e6beff", "#9a6324", "#fffac8", "#800000", "#aaffc3", "#808000", "#ffd8b1",
    "#000075", "#808080", "#ffffff", "#000000",
]
label_colors = {}

def label_color(layer_key, value):
    if (layer_key, value) not in label_colors:
        used = {col for (key, _), col in label_colors.items() if key == layer_key}
        free = [col for col in LABEL_PALETTE if col not in used] or LABEL_PALETTE
        label_colors[(layer_key, value)] = free[0]
    return label_colors[(layer_key, value)]

def view_options():
    return [{"label": spec["label"], "value": key} for key, spec in ANNO_LAYERS.items()]

def ensure_annotation_layer(label):
    text = (label or "").strip()
    for key, spec in ANNO_LAYERS.items():
        if key == text or spec["label"].lower() == text.lower():
            return key
    slug = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_") or "layer"
    base = slug
    n = 2
    while slug in ANNO_LAYERS and ANNO_LAYERS[slug]["label"] != text:
        slug = f"{base}_{n}"
        n += 1
    if slug not in ANNO_LAYERS:
        ANNO_LAYERS[slug] = {"label": text, "values": []}
    return slug

# Pattern-matching ids are hex-encoded so labels like "f_0.5" are safe inside Dash ids.
def box_id(layer_key, value=None):
    return json.dumps([layer_key, value]).encode().hex()

def box_key(index):
    layer_key, value = json.loads(bytes.fromhex(index).decode())
    return layer_key, value

def render_boxes(active, armed):
    """One box per annotation layer; every label is a clickable chip inside its box."""
    boxes = []
    for layer_key, spec in ANNO_LAYERS.items():
        counts = {}
        if df is not None and "pname_" + layer_key in df.columns:
            counts = df["pname_" + layer_key].value_counts().to_dict()
        chips = []
        for value in spec["values"]:
            index = box_id(layer_key, value)
            is_active = bool(active) and active.get("layer") == layer_key and active.get("value") == value
            chip_label = [
                html.Span(className="ista-dot", style={"background": label_color(layer_key, value)}),
                html.Span(value),
            ]
            if counts.get(value):
                chip_label.append(html.Span(str(counts[value]), className="ista-count"))
            chips.append(html.Div([
                html.Button(chip_label, id={"type": "chip", "index": index}, n_clicks=0, className="ista-chip-btn"),
                html.Button(
                    "remove?" if armed == index else "×",
                    id={"type": "chip-remove", "index": index},
                    n_clicks=0,
                    className="ista-x" + (" ista-x-armed" if armed == index else ""),
                    title="Remove this label and its annotations (click twice)",
                ),
            ], className="ista-chip" + (" ista-chip-active" if is_active else "")))
        chips.append(dcc.Input(
            id={"type": "new-label", "index": box_id(layer_key)},
            type="text", value="", placeholder="+ label", n_submit=0, className="ista-new-label",
        ))
        layer_index = box_id(layer_key)
        is_active_box = bool(active) and active.get("layer") == layer_key
        boxes.append(html.Div([
            html.Div([
                html.Span(spec["label"], className="ista-box-title"),
                html.Button(
                    "remove layer?" if armed == layer_index else "×",
                    id={"type": "layer-remove", "index": layer_index},
                    n_clicks=0,
                    className="ista-x ista-x-layer" + (" ista-x-armed" if armed == layer_index else ""),
                    title="Remove this layer and its annotations (click twice)",
                ),
            ], className="ista-box-head"),
            html.Div(chips, className="ista-chips"),
        ], className="ista-box" + (" ista-box-active" if is_active_box else "")))
    return boxes

def tool_label(text, key):
    return [text, html.Span(key, className="ista-key")]

# ----------------------------
def prepare_data(path):
    adata = load_adata(path)
    cell_wall_image = adata.uns['spatial']['cell_wall_image']
    cell_segm_image = adata.uns['spatial']['staining_image_mask']
    adata.obs.reset_index(inplace=True, drop=True)
    df = adata.obs
    state_dic = adata.uns["state_dic"]
    df["track_id"] = np.arange(df.shape[0])
    if len(state_dic) == 0:
        state_dic_layer = {}
        for track_id in df["track_id"]:
            state_dic_layer[track_id] = {"size":5,
                                         "col":"blue",
                                         "visible":True,
                                         "x":df.loc[track_id,"x"],
                                         "y":df.loc[track_id,"y"],
                                         "point_id":df.loc[track_id,"point_id"],
                                         "anno_name":"",
                                         "anno_val":"",
                                         "annotated":False,
                                         "selected":False}
        state_dic["empty_anno_layer"] = state_dic_layer
        drop_down_dic = {"empty_anno_layer":["empty_annotation"]}
    else:
        drop_down_dic = adata.uns["drop_down_dic"]
    state_dic_temp = dc(state_dic["empty_anno_layer"])
    return cell_wall_image, cell_segm_image, df, adata, state_dic, drop_down_dic, state_dic_temp

def migrate_flower_ids():
    """Rename old Flower IDs to the new scheme: stem -> Stem, IM stays, every other old ID gets
    its own unused FM_<n>. Returns {old: new} for the renamed IDs."""
    layer_key = "flower_id"
    if layer_key not in state_dic:
        return {}
    allowed = set(ANNO_LAYERS[layer_key]["values"])
    in_use = []
    for entry in state_dic[layer_key].values():
        if entry["annotated"] and entry["anno_val"] not in in_use:
            in_use.append(entry["anno_val"])
    mapping = {}
    taken = {value for value in in_use if value in allowed}
    n = 1
    for value in in_use:
        if value in allowed:
            continue
        if value.lower() == "stem":
            mapping[value] = "Stem"
            continue
        while f"FM_{n}" in taken:
            n += 1
        mapping[value] = f"FM_{n}"
        taken.add(mapping[value])
    if not mapping:
        return {}
    for entry in state_dic[layer_key].values():
        if entry["annotated"] and entry["anno_val"] in mapping:
            entry["anno_val"] = mapping[entry["anno_val"]]
    if "pname_" + layer_key in df.columns:
        df["pname_" + layer_key] = df["pname_" + layer_key].replace(mapping)
    # keep only IDs that cells actually carry, so stale old names are not saved again
    drop_down_dic[layer_key] = [mapping.get(value, value) for value in in_use]
    for new in mapping.values():
        if new not in ANNO_LAYERS[layer_key]["values"]:
            ANNO_LAYERS[layer_key]["values"].append(new)  # more than FM_8 needed
    return mapping

def sync_registry_from_data():
    """Add the layers/labels of a loaded sample to the boxes and take over their colors."""
    label_colors.clear()
    for layer_key, cells in state_dic.items():
        tallies = {}
        for entry in cells.values():
            if entry["annotated"]:
                tallies.setdefault(entry["anno_val"], Counter())[entry["col"]] += 1
        for value, tally in tallies.items():
            label_colors[(layer_key, value)] = tally.most_common(1)[0][0]
        # labels from the file only show up if cells still carry them
        if layer_key in drop_down_dic and layer_key != "empty_anno_layer":
            spec = ANNO_LAYERS.setdefault(layer_key, {"label": layer_key, "values": []})
            for value in drop_down_dic[layer_key]:
                if value in tallies and value not in spec["values"]:
                    spec["values"].append(value)

# ---------- Two synchronized views ----------
# Each view is a plain figure dict with a single trace holding all cells (point index == track_id).
# One trace keeps Plotly fast: with one trace per cell every update redrew thousands of traces.
# Selection lives in state_dic_temp, so both views paint selected cells the same way.
def point_style(track_id, layer_key):
    """Size comes from the slider; color from the label's box, golden while selected."""
    entry = state_dic.get(layer_key, state_dic["empty_anno_layer"])[track_id]
    if entry["annotated"]:
        col, text = label_color(layer_key, entry["anno_val"]), entry["anno_val"]
        label_col = col
    else:
        col, text, label_col = entry["col"], "—", ""
    if state_dic_temp[track_id]["selected"]:
        return HIGHLIGHT_COL, float(point_size * SELECTED_SIZE_FACTOR), text, label_col
    return col, float(point_size), text, label_col

def build_base_layout():
    global base_layout, view_rev
    view_rev += 1  # new uirevision -> views reset zoom after plot/rotate/cut
    base_layout = go.Layout(
        template="plotly_white", autosize=True,
        xaxis=dict(showgrid=False), yaxis=dict(showgrid=False),
        margin=dict(l=0, r=0, t=0, b=0),
        uirevision=view_rev,
        hovermode="closest",
        clickmode="event",
        showlegend=False,
        # an image trace (Cells view) would otherwise flip the y axis
        yaxis_autorange=True,
        images=[dict(
            source=Image.fromarray(cell_wall_image),
            xref="x", yref="y",
            x=min(df["x"]), y=max(df["y"]),
            xanchor="left", yanchor="top",
            layer="below", sizing="stretch",
            sizex=cell_wall_image.shape[1], sizey=cell_wall_image.shape[0],
        )],
    ).to_plotly_json()
    build_cell_lookup()

def current_dragmode():
    return 'lasso' if selection_mode == "lasso" else 'zoom'

# ---------- Cells view: the segmentation mask colored like the points ----------
# The mask is drawn as an image trace on top of the (invisible) point trace, so lasso still
# selects through the points while clicks and hovers inside a cell are mapped to it by pixel.
display_mode = "cells"  # "cells" or "points", switched in the View A header
cell_lookup = None       # set by build_cell_lookup()
CELL_ALPHA = {"selected": 1.0, "annotated": 0.75, "plain": 0.35}
cell_border = 2  # black outline width in pixels, set by the cell border slider (0 = none)
rgba_cache = {}

def build_cell_lookup():
    """Per pixel the track_id of the cell drawn there (-1: background), plus the outline pixels."""
    global cell_lookup
    cell_lookup = None
    if cell_segm_image is None or "cell_ID_mask" not in df.columns:
        return
    mask = np.asarray(cell_segm_image)
    if mask.ndim != 2:
        return
    ids = df["cell_ID_mask"].to_numpy(int)
    track_of_id = np.full(int(max(mask.max(), ids.max())) + 1, -1, dtype=np.int32)
    keep = ids > 0  # 0 = background (also the corner anchor points)
    track_of_id[ids[keep]] = np.arange(df.shape[0], dtype=np.int32)[keep]
    # Outlines are drawn on cell pixels only. Width 1: between two cells only one of them gets
    # the line (it would otherwise be 2 pixels wide), towards the background always the cell.
    # Width 2: both cells. Width 3: grown by one more pixel.
    cell = mask > 0
    diff_x = mask[:, 1:] != mask[:, :-1]
    diff_y = mask[1:, :] != mask[:-1, :]
    one_side = np.zeros(mask.shape, bool)
    one_side[:, 1:] |= diff_x
    one_side[1:, :] |= diff_y
    one_side[:, :-1] |= diff_x & ~cell[:, 1:]
    one_side[:-1, :] |= diff_y & ~cell[1:, :]
    both_sides = one_side.copy()
    both_sides[:, :-1] |= diff_x
    both_sides[:-1, :] |= diff_y
    borders = {0: np.zeros(mask.shape, bool), 1: one_side & cell, 2: both_sides & cell,
               3: binary_dilation(both_sides) & cell}
    cell_lookup = {"pixels": track_of_id[mask], "borders": borders,
                   "x0": float(df["x"].min()), "y0": float(df["y"].max()), "rev": view_rev}

def cells_active():
    return display_mode == "cells" and cell_lookup is not None

def track_at(x, y):
    """track_id of the cell under data coordinates (x, y), or None."""
    if cell_lookup is None or x is None or y is None:
        return None
    pixels = cell_lookup["pixels"]
    r = int(np.floor(cell_lookup["y0"] - float(y)))
    c = int(np.floor(float(x) - cell_lookup["x0"]))
    if 0 <= r < pixels.shape[0] and 0 <= c < pixels.shape[1] and pixels[r, c] >= 0:
        return int(pixels[r, c])
    return None

def event_track(point):
    """track_id for a clicked/hovered point of either the point trace or the cells image."""
    if point.get("curveNumber", 0) == 0 and isinstance(point.get("pointIndex"), int):
        return point["pointIndex"]
    return track_at(point.get("x"), point.get("y"))

def rgba(col):
    if col not in rgba_cache:
        try:
            rgba_cache[col] = to_rgba(col)
        except ValueError:
            rgba_cache[col] = to_rgba("gray")
    return rgba_cache[col]

def cells_image(layer_key):
    """PNG data URI of the mask, each cell in its point color."""
    entries = state_dic.get(layer_key, state_dic["empty_anno_layer"])
    lut = np.zeros((df.shape[0] + 1, 4), dtype=np.uint8)  # last row: transparent background
    for track_id in range(df.shape[0]):
        col = point_style(track_id, layer_key)[0]
        if state_dic_temp[track_id]["selected"]:
            alpha = CELL_ALPHA["selected"]
        elif entries[track_id]["annotated"]:
            alpha = CELL_ALPHA["annotated"]
        else:
            alpha = CELL_ALPHA["plain"]
        r, g, b, _ = rgba(col)
        lut[track_id] = (round(r * 255), round(g * 255), round(b * 255), round(alpha * 255))
    img = lut[cell_lookup["pixels"]]  # -1 picks the transparent last row
    img[cell_lookup["borders"][cell_border]] = (0, 0, 0, 255)
    buf = io.BytesIO()
    # flipped: the image trace puts row 0 at the bottom (see cells_trace)
    Image.fromarray(np.ascontiguousarray(img[::-1]), "RGBA").save(buf, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def cells_trace(layer_key):
    h = cell_lookup["pixels"].shape[0]
    return {
        "type": "image", "source": cells_image(layer_key),
        # pixel centres line up with the cell wall image in the layout
        "x0": cell_lookup["x0"] + 0.5, "dx": 1,  # row 0 of the flipped image is the bottom row
        "y0": cell_lookup["y0"] - h + 0.5, "dy": 1,
        "hoverinfo": "none",
    }

def view_styles(layer_key):
    cols, sizes, texts, label_cols = zip(*(point_style(t, layer_key) for t in range(df.shape[0])))
    return {"marker": {"color": list(cols), "size": list(sizes)},
            "hovertext": list(texts), "customdata": list(label_cols)}

def view_figure(layer_key, zoom=None):
    cells = cells_active()
    # in the Cells view the points stay as an invisible layer for lasso selection
    opacity = 0.0 if cells else 1.0
    trace = {
        "type": "scatter", "mode": "markers",
        "x": df["x"].to_numpy(float).tolist(), "y": df["y"].to_numpy(float).tolist(),
        # no Plotly tooltip: the label is shown in the field above each view
        "hoverinfo": "none",
        "showlegend": False,
        # disable Plotly auto-dimming
        "selected": {"marker": {"opacity": opacity}},
        "unselected": {"marker": {"opacity": opacity}},
        **view_styles(layer_key),
    }
    trace["marker"]["opacity"] = opacity
    layout = dict(base_layout, dragmode=current_dragmode())
    if zoom:
        layout["xaxis"] = dict(layout["xaxis"], range=zoom[0], autorange=False)
        layout["yaxis"] = dict(layout["yaxis"], range=zoom[1], autorange=False)
    if not cells:
        return {"data": [trace], "layout": layout}
    # lets the hover script map a pixel to its cell
    h, w = cell_lookup["pixels"].shape
    layout["meta"] = {"ista_cells": {"rev": cell_lookup["rev"], "w": w, "h": h,
                                     "x0": cell_lookup["x0"], "y0": cell_lookup["y0"]}}
    return {"data": [trace, cells_trace(layer_key)], "layout": layout}

def patch_view(layer_key, track_ids, dragmode=None):
    """Repaint the given cells. Small updates touch single entries, large ones resend the style arrays."""
    patch = Patch()
    if len(track_ids) > 200:
        styles = view_styles(layer_key)
        if cells_active():
            styles["marker"]["opacity"] = 0.0
        for key, value in styles.items():
            patch["data"][0][key] = value
    else:
        for track_id in track_ids:
            col, size, text, label_col = point_style(track_id, layer_key)
            patch["data"][0]["marker"]["color"][track_id] = col
            patch["data"][0]["marker"]["size"][track_id] = size
            patch["data"][0]["hovertext"][track_id] = text
            patch["data"][0]["customdata"][track_id] = label_col
    if cells_active() and track_ids:
        patch["data"][1]["source"] = cells_image(layer_key)
    if dragmode:
        patch["layout"]["dragmode"] = dragmode
    return patch

def save_data(adata, df, state_dic, cell_wall_image, cell_segm_image, out_path, drop_down_dic):
    adata.obs = df
    adata.uns['spatial']['cell_wall_image'] = cell_wall_image
    adata.uns['spatial']['staining_image_mask'] = cell_segm_image
    adata.uns["state_dic"] = state_dic
    adata.uns["drop_down_dic"] = drop_down_dic
    if out_path.endswith(".pkl"):
        with open(out_path, 'wb') as data_stream:
            pickle.dump(adata, data_stream)
    else:
        write_ista_h5ad(adata, out_path)

# Annotations live in nested dicts keyed by track_id (int), which .h5ad cannot hold,
# so they are stored as JSON text in uns and turned back into dicts on load.
STATE_KEY = "ista_state_dic"
DROP_DOWN_KEY = "ista_drop_down_dic"

def to_json_value(obj):
    return obj.item() if hasattr(obj, "item") else str(obj)

def write_ista_h5ad(adata, path):
    out = adata.copy()
    state, drop_down = out.uns.pop("state_dic", {}), out.uns.pop("drop_down_dic", {})
    out.uns[STATE_KEY] = json.dumps(state, default=to_json_value)
    out.uns[DROP_DOWN_KEY] = json.dumps(drop_down, default=to_json_value)
    out.obs_names = out.obs_names.astype(str)
    for col in out.obs.columns:
        if out.obs[col].dtype == object:  # mixed values (e.g. numbers and "") cannot be written
            out.obs[col] = out.obs[col].astype(str)
    out.write_h5ad(path)

def load_adata(path):
    """An iSTA .h5ad keeps its annotations; a raw Open-ST .h5ad is prepared for the app first.
    Old .pkl files still load."""
    if path.endswith(".pkl"):
        return read_py_object(path)
    adata = ad.read_h5ad(path)
    if STATE_KEY in adata.uns:
        state = json.loads(adata.uns.pop(STATE_KEY))
        adata.uns["state_dic"] = {layer: {int(track_id): entry for track_id, entry in cells.items()}
                                  for layer, cells in state.items()}
        adata.uns["drop_down_dic"] = json.loads(adata.uns.pop(DROP_DOWN_KEY, "{}"))
        return adata
    return correct_openst(adata)

R_EXPORT_SUFFIXES = ["_cell_wall_image.tif", "_staining_image_mask.tif",
                     "_cell_metadata.csv", "_gene_metadata.csv", "_count_mtx.hdf5"]

def export_prefix(sample, filename):
    """The sample's main annotation file exports as <sample>_..., any other file as <file name>_..."""
    stem = os.path.splitext(filename)[0] if filename.endswith(DATA_EXTENSIONS) else filename
    if sample != ROOT_SAMPLE and stem == f"{sample}_stitched_segmented_corrected_anno":
        return sample
    return stem

def export_for_r(adata, folder, prefix):
    """Images, cell/gene metadata and counts as separate files so they can be loaded with Seurat in R
    (same output as "Save Cut Data" in iSTA_pre_processing.ipynb)."""
    base = os.path.join(folder, prefix)
    Image.fromarray(adata.uns['spatial']['cell_wall_image']).save(base + "_cell_wall_image.tif")
    Image.fromarray(adata.uns['spatial']['staining_image_mask']).save(base + "_staining_image_mask.tif")
    adata.obs.to_csv(base + "_cell_metadata.csv")
    adata.var.to_csv(base + "_gene_metadata.csv")
    m_np = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X)
    with h5py.File(base + "_count_mtx.hdf5", 'w') as f:
        f.create_dataset("default", data=m_np)
    return [prefix + suffix for suffix in R_EXPORT_SUFFIXES]

def read_py_object(path):
    with open(path, 'rb') as data_stream:
        py_obj = pickle.load(data_stream)
    return py_obj

NEW_FILE = "__new_file__"  # value of the "+ New file name" entry in the file dropdown
ROOT_SAMPLE = "."  # data files directly in the working directory
DATA_EXTENSIONS = (".h5ad", ".pkl")  # .pkl: files saved by older versions of iSTA

def list_data_files(folder):
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [n for n in names if n.endswith(DATA_EXTENSIONS) and not n.startswith(".")
            and os.path.isfile(os.path.join(folder, n))]

def list_samples(directory):
    """Subfolders of the working directory that hold data files (one per sample)."""
    if not directory or not os.path.isdir(directory):
        return []
    samples = [ROOT_SAMPLE] if list_data_files(directory) else []
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        return samples
    for name in entries:
        full = os.path.join(directory, name)
        if not name.startswith(".") and os.path.isdir(full) and list_data_files(full):
            samples.append(name)
    return samples

def sample_options(samples):
    return [{"label": "(working directory)" if s == ROOT_SAMPLE else s, "value": s} for s in samples]

def file_options(files):
    return [{"label": f, "value": f} for f in files] + [{"label": "+ New file name…", "value": NEW_FILE}]

def default_file(files):
    """Prefer the sample's main annotation file (.h5ad before .pkl) over other files."""
    for ext in DATA_EXTENSIONS:
        for f in files:
            if f.endswith("_stitched_segmented_corrected_anno" + ext):
                return f
    for ext in DATA_EXTENSIONS:
        for f in files:
            if f.endswith(ext):
                return f
    return None

def save_name(filename):
    """Saving always writes .h5ad: a loaded .pkl is saved next to it as <name>.h5ad."""
    return os.path.splitext(filename)[0] + ".h5ad" if filename.endswith(".pkl") else filename

def correct_openst(adata):
    """Raw Open-ST AnnData -> what the app expects: 16-bit images, image corners as anchor
    points (they take the place of the background row 0) and y mirrored to match the image."""
    cell_wall_image = adata.uns['spatial']['cell_wall_image']
    cell_segm_image = adata.uns['spatial']['staining_image_mask']
    df = pd.DataFrame(adata.obsm['spatial'], columns=["y", "x"])
    cell_wall_image = np.array(cell_wall_image, dtype=np.uint16)
    cell_segm_image = np.array(cell_segm_image, dtype=np.uint16)
    adata.uns['spatial']['cell_wall_image'] = cell_wall_image
    adata.uns['spatial']['staining_image_mask'] = cell_segm_image
    anchor_points = np.array([
        [cell_wall_image.shape[0], 0],
        [0, 0],
        [cell_wall_image.shape[0], cell_wall_image.shape[1]],
        [0, cell_wall_image.shape[1]]
    ])
    df = np.array(df)
    df = np.concatenate((anchor_points, df[1:, :]))
    df = pd.DataFrame(df, columns=["y", "x"])
    df['y'] = (df['y'] - max(df['y'])) * (-1)

    adata_new = ad.concat([adata[0,:], adata], merge="same")
    adata_new = ad.concat([adata[0,:], adata_new], merge="same")
    adata_new = ad.concat([adata[0,:], adata_new], merge="same")
    adata_new.obs.reset_index(inplace=True, drop=True)
    adata_new.uns = adata.uns
    adata_new.obs["x"] = df["x"]
    adata_new.obs["y"] = df["y"]
    adata_new.uns["state_dic"] = {}
    adata_new.obs["point_id"] = adata_new.obs.index.values
    return adata_new

def highlight_point(click_data, track_ids_highlighted, highlight_size, color_val, state_dic_temp):
    track_id = click_data["points"][0]["pointIndex"]
    state_dic_temp[track_id]["visible"] = True
    state_dic_temp[track_id]["selected"] = True
    state_dic_temp[track_id]["col"] = color_val
    state_dic_temp[track_id]["size"] = highlight_size
    if track_id not in track_ids_highlighted:
        track_ids_highlighted.append(track_id)
    return track_id

def unannotated_cells(layer_key):
    """track_ids of real cells (not the image-corner anchors) without a label in layer_key."""
    cells = state_dic.get(layer_key, state_dic["empty_anno_layer"])
    real = df["cell_ID_mask"].to_numpy() > 0 if "cell_ID_mask" in df.columns else df["track_id"].to_numpy() >= 4
    return [int(t) for t, is_cell in zip(df["track_id"], real) if is_cell and not cells[t]["annotated"]]

def select_cells(track_ids):
    for track_id in track_ids:
        entry = state_dic_temp[track_id]
        entry.update(visible=True, selected=True, col=HIGHLIGHT_COL, size=point_size * SELECTED_SIZE_FACTOR)
        if track_id not in track_ids_highlighted:
            track_ids_highlighted.append(track_id)

def remove_highlighted_point(track_ids_highlighted, state_dic_temp):
    for track_id in track_ids_highlighted:
        state_dic_temp[track_id]["selected"] = False
    track_ids_highlighted.clear()

def add_annotation(df, pattern_name, pattern_value, color, state_dic, track_ids_highlighted,
                   drop_down_dic, state_dic_temp):
    if not pattern_name in list(drop_down_dic.keys()):
        drop_down_dic[pattern_name] = [pattern_value]
        state_dic[pattern_name] = dc(state_dic["empty_anno_layer"])
    else:
        if not pattern_value in drop_down_dic[pattern_name]:
            drop_down_dic[pattern_name].append(pattern_value)

    pattern_name_mod = "pname_" + pattern_name
    pattern_name_mod_col = "pcol_" + pattern_name
    pattern_name_mod_size = "psize_" + pattern_name

    if not pattern_name_mod in df.columns.values:
        df[pattern_name_mod] = np.full((df.shape[0], ), "")
        df[pattern_name_mod_col] = np.full((df.shape[0], ), "")
        df[pattern_name_mod_size] = np.full((df.shape[0], ), 0)

    for track_id in track_ids_highlighted:
        # annotated cells take the label color and keep their point size in this layer
        size = state_dic[pattern_name][track_id]["size"]
        state_dic[pattern_name][track_id]["anno_name"] = pattern_name
        state_dic[pattern_name][track_id]["anno_val"] = pattern_value
        state_dic[pattern_name][track_id]["annotated"] = True
        state_dic[pattern_name][track_id]["col"] = color
        state_dic[pattern_name][track_id]["selected"] = False

        sel = df["track_id"] == track_id
        df.loc[sel, pattern_name_mod] = pattern_value
        df.loc[sel, pattern_name_mod_col] = color
        df.loc[sel, pattern_name_mod_size] = size

        state_dic_temp[track_id]["selected"] = False
    track_ids_highlighted.clear()

def remove_annotation_val(df, pattern_name, pattern_value, drop_down_dic, state_dic):
    """Un-annotate every cell carrying pattern_value; returns the affected track_ids."""
    pattern_name_mod = "pname_" + pattern_name
    pattern_name_mod_col = "pcol_" + pattern_name
    pattern_name_mod_size = "psize_" + pattern_name

    track_ids_remove = []
    if pattern_name_mod in df.columns:
        sel = df[pattern_name_mod] == pattern_value
        track_ids_remove = df.loc[sel, "track_id"].tolist()
        df.loc[sel, pattern_name_mod] = ""
        df.loc[sel, pattern_name_mod_col] = ""
        df.loc[sel, pattern_name_mod_size] = 0

    for track_id in track_ids_remove:
        # back to the plain (un-annotated) look
        state_dic[pattern_name][track_id]["size"] = state_dic["empty_anno_layer"][track_id]["size"]
        state_dic[pattern_name][track_id]["col"] = state_dic["empty_anno_layer"][track_id]["col"]
        state_dic[pattern_name][track_id]["anno_name"] = ""
        state_dic[pattern_name][track_id]["anno_val"] = ""
        state_dic[pattern_name][track_id]["annotated"] = False

    drop_down_dic[pattern_name].remove(pattern_value)
    return track_ids_remove

def remove_annotation_cells(df, pattern_name, track_ids, state_dic):
    """Un-annotate the given cells in one layer; returns the cells that were annotated."""
    if pattern_name not in state_dic:
        return []
    removed = [track_id for track_id in track_ids if state_dic[pattern_name][track_id]["annotated"]]
    for track_id in removed:
        state_dic[pattern_name][track_id]["size"] = state_dic["empty_anno_layer"][track_id]["size"]
        state_dic[pattern_name][track_id]["col"] = state_dic["empty_anno_layer"][track_id]["col"]
        state_dic[pattern_name][track_id]["anno_name"] = ""
        state_dic[pattern_name][track_id]["anno_val"] = ""
        state_dic[pattern_name][track_id]["annotated"] = False
    pattern_name_mod = "pname_" + pattern_name
    if pattern_name_mod in df.columns:
        sel = df["track_id"].isin(removed)
        df.loc[sel, pattern_name_mod] = ""
        df.loc[sel, "pcol_" + pattern_name] = ""
        df.loc[sel, "psize_" + pattern_name] = 0
    return removed

def remove_annotation_id(df, pattern_name, drop_down_dic, state_dic):
    track_ids_remove = []
    for pattern_value in list(drop_down_dic[pattern_name]):
        track_ids_remove += remove_annotation_val(df, pattern_name, pattern_value, drop_down_dic, state_dic)

    pattern_name_mod = "pname_" + pattern_name
    pattern_name_mod_col = "pcol_" + pattern_name
    pattern_name_mod_size = "psize_" + pattern_name
    df.drop(columns=[pattern_name_mod, pattern_name_mod_col, pattern_name_mod_size], inplace=True, errors="ignore")
    drop_down_dic.pop(pattern_name)
    return track_ids_remove

def rotate_point_cloud(df, theta):
    theta = np.radians(theta)
    c, s = np.cos(theta), np.sin(theta)
    rot_mat = np.array(((c, -s), (s, c)))
    coords = np.array(df.loc[:,["x","y"]])
    coords_rot = np.matmul(coords, rot_mat)
    df["x"] = coords_rot[:,0]
    df["y"] = coords_rot[:,1]
    return df

def cut_data(df, cell_wall_image, cell_segm_image, adata, x_min_new, x_max_new, y_min_new, y_max_new, state_dic, state_dic_temp):
    x_min_old, y_max_old = min(df["x"]), max(df["y"])

    idx_row_start = abs(int(np.floor(y_max_old - y_max_new)))
    idx_row_end = abs(int(np.floor(y_max_old - y_min_new)))
    idx_col_start = abs(int(np.floor(x_min_new - x_min_old)))
    idx_col_end = abs(int(np.floor(x_max_new - x_min_old)))

    up_left_ref_point = [x_min_new, y_max_new]
    bottom_left_ref_point = [x_min_new, y_min_new]
    bottom_right_ref_point = [x_max_new, y_min_new]
    up_right_ref_point = [x_max_new, y_max_new]

    adata.obs["x"] = np.array(df["x"])
    adata.obs["y"] = np.array(df["y"])

    pseudo_cells = adata[0:4,:]
    true_cells = adata[4:adata.shape[0],:]

    pseudo_cells.obs["x"] = [up_left_ref_point[0], bottom_right_ref_point[0], bottom_left_ref_point[0], up_right_ref_point[0]]
    pseudo_cells.obs["y"] = [up_left_ref_point[1], bottom_right_ref_point[1], bottom_left_ref_point[1], up_right_ref_point[1]]

    sel_x = np.logical_and(np.array(true_cells.obs["x"] >= up_left_ref_point[0]), np.array(true_cells.obs["x"] <= bottom_right_ref_point[0]))
    sel_y = np.logical_and(np.array(true_cells.obs["y"] >= bottom_right_ref_point[1]), np.array(true_cells.obs["y"] <= up_left_ref_point[1]))
    sel_cells = np.logical_and(sel_x, sel_y)

    true_cells_new = true_cells[sel_cells,:]

    adata_new = ad.concat([pseudo_cells, true_cells_new], merge="same")
    adata_new.obs.reset_index(inplace=True, drop=True)
    adata_new.uns = adata.uns

    df = adata_new.obs

    cell_wall_image = np.array(cell_wall_image)[idx_row_start:idx_row_end, idx_col_start:idx_col_end]
    cell_segm_image = np.array(cell_segm_image)[idx_row_start:idx_row_end, idx_col_start:idx_col_end]

    for anno_layer in list(state_dic.keys()):
        new_anno_layer_dic = {}
        i = 0
        for track_id in df["track_id"]:
            new_anno_layer_dic[i] = dc(state_dic[anno_layer][track_id])
            i += 1
        state_dic[anno_layer] = new_anno_layer_dic

    df["track_id"] = df.index.values

    state_dic_temp = dc(state_dic["empty_anno_layer"])
    return df, cell_wall_image, cell_segm_image, adata_new, state_dic_temp

def re_draw_graph(df, im, state_dic):
    fig = go.Figure()
    im_width = im.shape[1]
    im_heigth = im.shape[0]
    state_dic_new = {}
    im = Image.fromarray(im)

    for i in range(df.shape[0]):
        x_coord, y_coord = df.loc[i, "x"], df.loc[i, "y"]
        fig.add_trace(
            go.Scatter(
                x=[x_coord], y=[y_coord],
                mode='markers',
                visible=True, showlegend=False,
                marker=dict(size=4, color="blue", showscale=False)
            )
        )
        state_dic_new[i] = {"size":5, "col":"blue", "visible":True, "anno_name":"", "anno_val":"", "annotated":False, "selected":False}

    fig.update_layout(
        template="plotly_white", autosize=True,
        xaxis_showgrid=False, yaxis_showgrid=False,
        margin=dict(l=0, r=0, t=0, b=0),
        uirevision="keep",
        hovermode="closest",
        clickmode="event"
    )
    fig.update_traces(
        selected=dict(marker=dict(opacity=1.0)),
        unselected=dict(marker=dict(opacity=1.0))
    )

    fig.add_layout_image(
        source=im,
        xref="x", yref="y",
        x=min(df["x"]), y=max(df["y"]),
        xanchor="left", yanchor="top",
        layer="below", sizing="stretch",
        sizex=im_width, sizey=im_heigth
    )
    return fig, state_dic_new

def rotate_data(cell_wall_image, cell_segm_image, df, theta):
    cell_wall_image = Image.fromarray(cell_wall_image)
    cell_segm_image = Image.fromarray(cell_segm_image)
    cell_wall_image = cell_wall_image.rotate(theta, expand=True)
    cell_segm_image = cell_segm_image.rotate(theta, expand=True)
    df = rotate_point_cloud(df, -theta)
    return np.array(cell_wall_image), np.array(cell_segm_image), df

# ---------- Brush & Lasso helpers ----------
def highlight_point_with_neighbors(hover_or_click_data, track_ids_highlighted,
                                   highlight_size, color_val, state_dic_temp,
                                   df, brush_radius_px: float = 0.0):
    """Single-point highlight + optional neighbor radius around it. Returns touched track_ids."""
    if not hover_or_click_data or "points" not in hover_or_click_data:
        return []
    # center point
    touched = [highlight_point(hover_or_click_data, track_ids_highlighted, highlight_size, color_val, state_dic_temp)]

    # neighbors (optional)
    if brush_radius_px and brush_radius_px > 0 and len(df) > 0:
        track_id = hover_or_click_data["points"][0]["pointIndex"]
        X = df["x"].to_numpy(float); Y = df["y"].to_numpy(float)
        cx, cy = float(X[track_id]), float(Y[track_id])
        R2 = float(brush_radius_px)**2
        d2 = (X - cx)**2 + (Y - cy)**2
        neigh_ids = np.where(d2 <= R2)[0].tolist()
        for nid in neigh_ids:
            fake_click = {"points": [{"pointIndex": int(nid)}]}
            touched.append(highlight_point(fake_click, track_ids_highlighted, highlight_size, color_val, state_dic_temp))
    return touched

def highlight_points_from_selectedData(selectedData, track_ids_highlighted,
                                       highlight_size, color_val, state_dic_temp,
                                       df, brush_radius_px: float = 0.0):
    """
    Highlight points from lasso/box 'selectedData'.
    Optionally expand selection by neighbor radius (in data units). Returns touched track_ids.
    """
    if not selectedData or "points" not in selectedData:
        return []
    centers = []
    touched = []
    for p in selectedData["points"]:
        if p.get("curveNumber", 0) != 0 or not isinstance(p.get("pointIndex"), int):
            continue
        centers.append(p["pointIndex"])
        fake_click = {"points": [{"pointIndex": p["pointIndex"]}]}
        touched.append(highlight_point(fake_click, track_ids_highlighted, highlight_size, color_val, state_dic_temp))

    if brush_radius_px and brush_radius_px > 0 and len(df) > 0:
        X = df["x"].to_numpy(float); Y = df["y"].to_numpy(float)
        R2 = float(brush_radius_px)**2
        for c in centers:
            cx, cy = float(X[c]), float(Y[c])
            d2 = (X - cx)**2 + (Y - cy)**2
            neigh_ids = np.where(d2 <= R2)[0].tolist()
            for nid in neigh_ids:
                fake_click = {"points": [{"pointIndex": int(nid)}]}
                touched.append(highlight_point(fake_click, track_ids_highlighted, highlight_size, color_val, state_dic_temp))
    return touched

# define external .css style sheet to make buttons and fields look better
external_stylesheets = ['https://codepen.io/chriddyp/pen/bWLwgP.css']

# create the app instance
app = Dash(__name__, external_stylesheets=external_stylesheets)
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            .ista-key {
                display: inline-block; margin-left: 6px; padding: 0 5px; min-width: 10px;
                border: 1px solid currentColor; border-radius: 4px; opacity: .7;
                font-size: 10px; line-height: 16px; text-align: center;
            }
            .ista-sel-info { color: #6b7280; margin-left: 8px; }
            .ista-box {
                border: 1px solid #fdba74; border-radius: 10px; background: #fff;
                padding: 8px 10px 10px; margin-bottom: 10px;
            }
            .ista-box-active { border-color: #ff8c00; box-shadow: 0 0 0 2px rgba(255,140,0,.25); }
            .ista-box-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 6px; }
            .ista-box-title { color: #ea580c; font-weight: 600; font-size: 14px; }
            .ista-chips { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
            .ista-chip {
                display: inline-flex; align-items: center;
                border: 1px solid #e5e7eb; border-radius: 999px; background: #f9fafb;
            }
            .ista-chip-active { border-color: #ff8c00; background: #fff7ed; box-shadow: 0 0 0 1px #ff8c00; }
            button.ista-chip-btn {
                display: inline-flex !important; align-items: center; gap: 6px;
                height: 26px !important; margin: 0 !important; padding: 0 4px 0 8px !important;
                border: none !important; border-radius: 999px !important; background: transparent !important;
                text-transform: none !important; letter-spacing: normal !important;
                font-size: 13px !important; font-weight: 500 !important; line-height: 26px !important;
                color: #111827 !important; box-shadow: none !important;
            }
            .ista-dot {
                width: 10px; height: 10px; border-radius: 50%;
                border: 1px solid rgba(0,0,0,.3); display: inline-block; flex: 0 0 auto;
            }
            .ista-count { color: #6b7280; font-size: 11px; }
            button.ista-x {
                width: 22px !important; height: 22px !important; min-width: 22px !important;
                margin: 0 2px 0 0 !important; padding: 0 !important; border: none !important;
                border-radius: 999px !important; background: transparent !important; color: #9ca3af !important;
                font-size: 15px !important; line-height: 22px !important; letter-spacing: 0 !important;
                text-transform: none !important; box-shadow: none !important;
            }
            .ista-chip button.ista-x { visibility: hidden; }
            .ista-chip:hover button.ista-x, .ista-chip button.ista-x-armed { visibility: visible; }
            button.ista-x:hover { background: #fee2e2 !important; color: #b91c1c !important; }
            button.ista-x-armed {
                width: auto !important; padding: 0 8px !important;
                background: #dc2626 !important; color: #fff !important; font-size: 11px !important;
            }
            input.ista-new-label {
                width: 90px !important; height: 26px !important; margin: 0 !important; padding: 0 10px !important;
                border: 1px dashed #d1d5db !important; border-radius: 999px !important;
                font-size: 13px !important; box-shadow: none !important;
            }
            input.ista-new-layer {
                width: 100% !important; height: 36px !important; margin: 0 0 8px !important; padding: 0 12px !important;
                border: 1px dashed #d1d5db !important; border-radius: 10px !important;
                font-size: 13px !important; box-sizing: border-box;
            }
            .ista-toolbar { align-items: center; gap: 8px; margin-bottom: 6px; flex-wrap: nowrap; }
            button.ista-tool-btn {
                height: 30px !important; line-height: 30px !important; padding: 0 12px !important;
                margin: 0 !important; font-size: 11px !important; flex: 0 0 auto;
            }
            .ista-tool-label { font-size: 13px; color: #374151; white-space: nowrap; margin-left: 10px; min-width: 84px; text-align: right; }
            .ista-tool-slider { width: 130px; flex: 0 0 130px; }
            .ista-tool-slider .rc-slider { margin: 0 !important; padding: 0 !important; }
            .ista-tool-slider > div { padding: 0 !important; }
            .ista-view-head { display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }
            .ista-view-title { font-weight: 600; color: #ea580c; white-space: nowrap; }
            .ista-hover {
                display: flex; align-items: center; gap: 6px; flex: 0 0 180px; height: 36px;
                padding: 0 4px; box-sizing: border-box; overflow: hidden; white-space: nowrap;
                font-size: 14px; font-weight: 600;
            }
            .ista-inline-btn {
                margin: 0 !important;
                flex: 0 0 auto;
                white-space: nowrap;
                height: 38px !important;
                padding: 0 14px !important;
                letter-spacing: .04rem !important;
                cursor: pointer;
            }
            button.ista-btn-import:active { background-color: #1e3a8a !important; }
            button.ista-btn-plot:active { background-color: #c2410c !important; }
            button.ista-btn-import:disabled,
            button.ista-btn-plot:disabled { opacity: 1 !important; cursor: wait !important; }
            .ista-spin {
                width: 16px; height: 16px; flex: 0 0 auto;
                border: 2px solid rgba(128,128,128,.35);
                border-top-color: #2563eb;
                border-radius: 50%;
                animation: ista-spin .7s linear infinite;
            }
            @keyframes ista-spin { to { transform: rotate(360deg); } }
        </style>
        <script>
            // Annotation tab shortcuts: each key presses a (possibly hidden) button.
            var ISTA_KEYS = {
                "Enter": "annotate_enter",          // annotate selection with the active label
                "Escape": "remove_highlight",       // clear the whole selection
                "Delete": "delete_annotation",      // remove annotation of selected cells
                "Backspace": "delete_annotation",   // the Mac "delete" key
                "c": "select_click_mode",
                "b": "select_brush_mode",
                "l": "select_lasso_mode",
                "u": "select_unannotated"
            };
            // Hover: the point under the mouse grows 1.2x in both views and its label is shown above each view.
            // Done on the SVG directly so it is instant and does not touch the figures held by Dash.
            var istaHovered = null;
            function istaGraphs() {
                return ["graph_a", "graph_b"].map(function (id) {
                    var c = document.getElementById(id);
                    return c && c.querySelector(".js-plotly-plot");
                });
            }
            function istaPoint(gd, idx) {
                var pts = gd.querySelectorAll(".scatterlayer path.point");
                // points are drawn in data order, so try the direct position first
                var p = pts[idx];
                if (p && p.__data__ && p.__data__.i === idx) return p;
                for (var i = 0; i < pts.length; i++) {
                    if (pts[i].__data__ && pts[i].__data__.i === idx) return pts[i];
                }
                return null;
            }
            function istaShowLabel(view, gd, idx) {
                var el = document.getElementById("hover_" + view);
                if (!el) return;
                el.textContent = "";
                var tr = (idx !== null && gd && gd.data) ? gd.data[0] : null;
                if (!tr) return;
                var col = tr.customdata && tr.customdata[idx];
                if (col) {
                    var dot = document.createElement("span");
                    dot.className = "ista-dot";
                    dot.style.background = col;
                    el.appendChild(dot);
                }
                var txt = document.createElement("span");
                txt.textContent = (tr.hovertext && tr.hovertext[idx]) || "—";
                el.appendChild(txt);
            }
            // Cells view: the hovered cell is drawn again on a canvas over the plot,
            // twice as big around its centre point, with a black outline.
            var istaCellPixels = {idx: null, rev: null, list: null};
            function istaPixelsOf(idx, m) {
                if (istaCellPixels.idx !== idx || istaCellPixels.rev !== m.rev) {
                    var list = [], px = istaLookup.pixels;
                    for (var k = 0; k < px.length; k++) if (px[k] === idx) list.push(k);
                    istaCellPixels = {idx: idx, rev: m.rev, list: list};
                }
                return istaCellPixels.list;
            }
            function istaCanvas(gd) {
                var holder = gd.querySelector(".svg-container");
                if (!holder) return null;
                var cv = holder.querySelector("canvas.ista-cell-hover");
                if (!cv) {
                    cv = document.createElement("canvas");
                    cv.className = "ista-cell-hover";
                    cv.style.position = "absolute";
                    cv.style.pointerEvents = "none";
                    holder.appendChild(cv);
                }
                return cv;
            }
            function istaClearCell(gd) {
                var cv = gd && gd.querySelector("canvas.ista-cell-hover");
                if (cv) cv.getContext("2d").clearRect(0, 0, cv.width, cv.height);
            }
            function istaDrawCell(gd, idx) {
                var m = gd.layout && gd.layout.meta && gd.layout.meta.ista_cells;
                var fl = gd._fullLayout, tr = gd.data && gd.data[0];
                if (!m || !fl || !tr || !istaLookupReady(m)) return false;
                var list = istaPixelsOf(idx, m);
                var cv = istaCanvas(gd);
                if (!cv || !list.length) return false;
                // the axes, not fl._size: with the image's fixed aspect ratio the plot area is shrunk
                var xa = fl.xaxis, ya = fl.yaxis, dpr = window.devicePixelRatio || 1;
                var s = {l: xa._offset, t: ya._offset, w: xa._length, h: ya._length};
                cv.style.left = s.l + "px"; cv.style.top = s.t + "px";
                cv.style.width = s.w + "px"; cv.style.height = s.h + "px";
                cv.width = Math.round(s.w * dpr); cv.height = Math.round(s.h * dpr);
                var ctx = cv.getContext("2d");
                ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
                var cx = tr.x[idx], cy = tr.y[idx], scale = 1.2, pad = 1;  // pad: outline width in data pixels
                function rect(k, grow) {
                    // pixel k covers x0+c .. x0+c+1 and y0-r-1 .. y0-r; grown, then scaled around (cx, cy)
                    var r = Math.floor(k / m.w), c = k - r * m.w;
                    var xl = cx + scale * (m.x0 + c - grow - cx), xr = cx + scale * (m.x0 + c + 1 + grow - cx);
                    var yt = cy + scale * (m.y0 - r + grow - cy), yb = cy + scale * (m.y0 - r - 1 - grow - cy);
                    var px = xa.l2p(xl), py = ya.l2p(yt);
                    ctx.fillRect(px - 0.3, py - 0.3, xa.l2p(xr) - px + 0.6, ya.l2p(yb) - py + 0.6);
                }
                ctx.clearRect(0, 0, s.w, s.h);
                ctx.fillStyle = "#000";
                list.forEach(function (k) { rect(k, pad); });
                ctx.fillStyle = (tr.marker && tr.marker.color && tr.marker.color[idx]) || "#999";
                list.forEach(function (k) { rect(k, 0); });
                return true;
            }
            function istaUnhover() {
                istaGraphs().forEach(function (gd, i) {
                    if (gd && istaHovered !== null) {
                        var p = istaPoint(gd, istaHovered);
                        if (p && p.dataset.istaT !== undefined) {
                            p.setAttribute("transform", p.dataset.istaT);
                            delete p.dataset.istaT;
                        }
                    }
                    istaClearCell(gd);
                    istaShowLabel(["a", "b"][i], gd, null);
                });
                istaHovered = null;
            }
            function istaHover(idx) {
                if (istaHovered === idx) return;
                istaUnhover();
                istaHovered = idx;
                istaGraphs().forEach(function (gd, i) {
                    if (!gd) return;
                    if (!istaDrawCell(gd, idx)) {
                        var p = istaPoint(gd, idx);
                        if (p) {
                            var t = p.getAttribute("transform") || "";
                            p.dataset.istaT = t;
                            p.setAttribute("transform", t + " scale(1.2)");
                        }
                    }
                    istaShowLabel(["a", "b"][i], gd, idx);
                });
            }
            // Cells view: per-pixel track_ids, fetched once per plot (see /ista/cell_lookup)
            var istaLookup = {rev: null, pixels: null, loading: false};
            function istaLookupReady(m) {
                if (istaLookup.rev === m.rev) return true;
                if (!istaLookup.loading) {
                    istaLookup.loading = true;
                    fetch("/ista/cell_lookup").then(function (r) { return r.arrayBuffer(); }).then(function (buf) {
                        istaLookup = {rev: m.rev, pixels: new Int32Array(buf), loading: false};
                    }).catch(function () { istaLookup.loading = false; });
                }
                return false;
            }
            function istaCellAt(gd, p) {
                var m = gd.layout && gd.layout.meta && gd.layout.meta.ista_cells;
                if (!m || !istaLookupReady(m)) return null;
                var r = Math.floor(m.y0 - p.y), c = Math.floor(p.x - m.x0);
                if (r < 0 || r >= m.h || c < 0 || c >= m.w) return null;
                var idx = istaLookup.pixels[r * m.w + c];
                return idx >= 0 ? idx : null;
            }
            // Zoom/pan in one view is applied to the other; double-click resets both.
            var istaSyncing = false;
            function istaSyncZoom(src, ev) {
                if (istaSyncing || !ev) return;
                var keys = Object.keys(ev).filter(function (k) { return /^[xy]axis\\./.test(k); });
                if (!keys.length) return;
                var update;
                if (keys.some(function (k) { return /autorange$/.test(k); })) {
                    update = {"xaxis.autorange": true, "yaxis.autorange": true};
                } else {
                    var fl = src._fullLayout;
                    update = {"xaxis.range": fl.xaxis.range.slice(), "yaxis.range": fl.yaxis.range.slice()};
                }
                istaGraphs().forEach(function (gd) {
                    if (!gd || gd === src || !gd._fullLayout) return;
                    istaSyncing = true;
                    try {
                        Promise.resolve(Plotly.relayout(gd, update)).then(function () { istaSyncing = false; },
                                                                  function () { istaSyncing = false; });
                    } catch (e) { istaSyncing = false; }
                });
            }
            setInterval(function () {
                istaGraphs().forEach(function (gd) {
                    if (gd && gd.on && !gd._istaHover) {
                        gd._istaHover = true;
                        gd.on("plotly_hover", function (ev) {
                            var p = ev.points && ev.points[0];
                            if (!p) return;
                            if (p.curveNumber === 0) { istaHover(p.pointIndex); return; }
                            var idx = istaCellAt(gd, p);
                            if (idx === null) istaUnhover(); else istaHover(idx);
                        });
                        gd.on("plotly_relayout", function (ev) { istaUnhover(); istaSyncZoom(gd, ev); });
                        gd.on("plotly_unhover", istaUnhover);
                    }
                });
            }, 500);

            document.addEventListener("keydown", function (e) {
                if (e.metaKey || e.ctrlKey || e.altKey) return;
                var id = ISTA_KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
                if (!id) return;
                var t = e.target, tag = t && t.tagName;
                if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (t && t.isContentEditable)) return;
                var panel = document.getElementById("panel_annotation");
                if (!panel || panel.style.display === "none") return;
                var btn = document.getElementById(id);
                if (btn) { e.preventDefault(); btn.click(); }
            });
        </script>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""
track_ids_highlighted = []
selection_mode = None  # None (off), "click", "brush" or "lasso"
HOVER_THROTTLE_SEC = 0.06  # ~16 Hz
point_size = 10  # set by the point size slider
SELECTED_SIZE_FACTOR = 3
HIGHLIGHT_COL = "#FFD700"  # golden
last_hover_ts = 0.0

working_directory = '/Volumes/work_storg/hu_box_sync/Completed_Section_Annotations'
default_sample = 'R2_S1'
sample_list = list_samples(working_directory)
if default_sample not in sample_list:
    default_sample = sample_list[0] if sample_list else None
sample_files = list_data_files(os.path.join(working_directory, default_sample)) if default_sample else []

drop_down_dic = {"empty_anno_layer":["empty_annotation"]}
df = None  # set by Import Data
views_ready = False  # True once Plot Data has drawn both views
base_layout = None
view_rev = 0
rotation_optins = [0,90,180,270]
fig = go.Figure()
fig.update_layout(template="plotly_white", autosize=True, margin=dict(l=0, r=0, t=0, b=0))
GRAPH_CONFIG = {
    "doubleClick": "reset",
    "displaylogo": False,
    "displayModeBar": True,
    "scrollZoom": True,
    "responsive": True,
    "modeBarButtonsToAdd": ["lasso2d", "select2d"]
}

def view_panel(view, layer_key):
    head = [
        html.Span(f"View {view.upper()}", className="ista-view-title"),
        html.Div(
            dcc.Dropdown(id=f"view_{view}", options=view_options(), value=layer_key, clearable=False),
            style={"flex": "1", "minWidth": "0"},
        ),
        # filled by the hover script in index_string
        html.Div(id=f"hover_{view}", className="ista-hover"),
    ]
    if view == "a":
        head.append(html.Button("Show points", id="toggle_display", n_clicks=0, className="ista-tool-btn",
                                title="Switch both views between points and segmented cells"))
        head.append(html.Button("Hide B ›", id="toggle_view_b", n_clicks=0, className="ista-tool-btn",
                                title="Collapse or expand View B"))
    return html.Div([
        html.Div(head, className="ista-view-head"),
        dcc.Graph(id=f"graph_{view}", figure=fig, style={"height": "80vh", "width": "100%"}, config=GRAPH_CONFIG),
    ], id=f"panel_view_{view}", style=VIEW_SHOW)

# ------------------ LAYOUT ------------------
app.layout = html.Div([
    html.Div([
        html.Button("Read-write data", id="tab_read_write", n_clicks=0, style=TAB_ACTIVE),
        html.Button("Rotation and cutting", id="tab_rotation_cutting", n_clicks=0, style=TAB_INACTIVE),
        html.Button("Annotation", id="tab_annotation", n_clicks=0, style=TAB_INACTIVE),
    ], style={"display": "flex", "flexDirection": "row", "alignItems": "flex-end", "marginBottom": "8px"}),
    # Selection toolbar (Annotation tab). A selection mode is active while its button is
    # orange; clicking it again turns selection off. Keys are handled in index_string.
    html.Div([
        html.Button(tool_label("Click", "C"), id='select_click_mode', n_clicks=0, className="ista-tool-btn", style=BTN_INACTIVE),
        html.Button(tool_label("Brush", "B"), id='select_brush_mode', n_clicks=0, className="ista-tool-btn", style=BTN_INACTIVE),
        html.Button(tool_label("Lasso", "L"), id='select_lasso_mode', n_clicks=0, className="ista-tool-btn", style=BTN_INACTIVE),
        html.Button(tool_label("Unannotated", "U"), id='select_unannotated', n_clicks=0, className="ista-tool-btn",
                    title="Select every cell without a label in the layer shown in view A"),
        html.Button(tool_label("Clear", "Esc"), id='remove_highlight', n_clicks=0, className="ista-tool-btn"),
        html.Button(tool_label("Delete", "Del"), id='delete_annotation', n_clicks=0, className="ista-tool-btn"),
        html.Span("Brush size 0", id="brush_radius_label", className="ista-tool-label"),
        html.Div(dcc.Slider(id='brush_radius_px', min=0, max=100, step=1, value=0, marks=None),
                 className="ista-tool-slider"),
        html.Span(f"Point size {point_size}", id="point_size_label", className="ista-tool-label"),
        # selected cells are drawn SELECTED_SIZE_FACTOR times bigger
        html.Div(dcc.Slider(id='point_size', min=1, max=30, step=1, value=point_size, marks=None),
                 className="ista-tool-slider"),
        html.Span(f"Cell border {cell_border}", id="cell_border_label", className="ista-tool-label"),
        # outline width in the Cells view
        html.Div(dcc.Slider(id='cell_border', min=0, max=3, step=1, value=cell_border, marks=None),
                 className="ista-tool-slider"),
        html.Span(id="selection_info", className="ista-sel-info"),
    ], id="anno_toolbar", className="ista-toolbar", style=PANEL_HIDE),
    html.Div([
        html.Div([
            html.Div([
                html.Div([
                    html.Div("Working directory:"),
                    dcc.Input(
                        id='working_directory',
                        value=working_directory,
                        type='text',
                        style={"width": "1568px", "maxWidth": "100%", "boxSizing": "border-box"},
                    ),
                ], style={"marginBottom": "6px"}),
                html.Div([
                    html.Div([
                        html.Div("Sample:"),
                        dcc.Dropdown(
                            id='sample_name',
                            options=sample_options(sample_list),
                            value=default_sample,
                            clearable=False,
                            placeholder="Sample",
                        ),
                    ], style={"flex": "0 0 120px", "minWidth": "0"}),
                    html.Div([
                        html.Div("File:"),
                        dcc.Dropdown(
                            id='file_name',
                            options=file_options(sample_files),
                            value=default_file(sample_files),
                            clearable=False,
                            placeholder="File",
                        ),
                        # shown while "+ New file name" is chosen; Enter adds the name to the file dropdown
                        dcc.Input(
                            id='new_file_name', type='text', value="", n_submit=0,
                            placeholder="New file name, then Enter",
                            style={"display": "none"},
                        ),
                    ], style={"flex": "0 1 530px", "minWidth": "0"}),
                    # top margin lines the buttons up with the dropdowns below their labels
                    html.Div([
                        html.Button(
                            id='import_data_button', n_clicks=0, children="Import Data",
                            className="ista-inline-btn ista-btn-import", style=IMPORT_IDLE,
                        ),
                        html.Button(
                            id='plot_data_button', n_clicks=0, children="Plot Data",
                            className="ista-inline-btn ista-btn-plot", style=PLOT_IDLE,
                        ),
                        html.Button(id='save_data_button', n_clicks=0, children="Save Data", className="ista-inline-btn"),
                        html.Div(
                            [html.Span(className="ista-spin"), html.Span(id="io_status_text")],
                            id="io_status",
                            style=IO_STATUS_OFF,
                        ),
                        html.Div(id="save_info", style={"fontSize": "14px"}),
                    ], style={"display": "flex", "alignItems": "center", "gap": "8px", "marginTop": "24px"}),
                ], style={"display": "flex", "flexWrap": "wrap", "alignItems": "flex-start", "gap": "8px", "rowGap": "6px"}),
            ], id="panel_read_write", style=PANEL_SHOW),
            html.Div([
                html.Div(["Rotation"]),
                html.Div([
                    html.Div([dcc.Dropdown(rotation_optins, id='drop-down_rotation')], style={'width': '140px'}),
                    html.Div([html.Button(id='rotate', n_clicks=0, children="Rotate Data")]),
                ], style={'display': 'flex', "gap": "8px", "alignItems": "center"}),

                html.Div(["Cutting"], style={"marginTop": "16px"}),
                html.Div([
                    html.Div(["x min", dcc.Input(id='x_min', value=-1000, type='number', style=CUT_INPUT)]),
                    html.Div(["x max", dcc.Input(id='x_max', value=-1000, type='number', style=CUT_INPUT)]),
                    html.Div(["y min", dcc.Input(id='y_min', value=1500, type='number', style=CUT_INPUT)]),
                    html.Div(["y max", dcc.Input(id='y_max', value=2000, type='number', style=CUT_INPUT)]),
                ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "4px 8px"}),
                html.Button(id='cut_data_button', n_clicks=0, children="Cut Data", style={"marginTop": "8px"}),
            ], id="panel_rotation_cutting", style=PANEL_HIDE),

            html.Div([
                # Annotation layers: one box per layer, one chip per label
                html.Div(render_boxes(None, None), id="anno_boxes"),
                dcc.Input(
                    id="new_layer", type="text", value="", n_submit=0,
                    placeholder="+ New annotation layer (type, then Enter)",
                    className="ista-new-layer",
                ),
                html.Button(id="annotate_enter", n_clicks=0, style={"display": "none"}),
            ], id="panel_annotation", style=PANEL_HIDE),
        ], id="menu_column", style=MENU_TOP),
        html.Div([
            html.Div([
                view_panel("a", "flower_id"),
                view_panel("b", "organ_domain_id"),
            ], style={"display": "flex", "gap": "12px"}),
        ], style={"flex": "1 1 auto", "minWidth": "0"}),
    ], id="main_row", style=MAIN_STACK),
    dcc.Store(id="selection_mode"),
    dcc.Store(id="brush_hover"),
    dcc.Store(id="display_mode", data={"mode": "cells"}),
    dcc.Store(id="active_label"),
    dcc.Store(id="armed_remove"),
    dcc.Store(id="data_rev"),
    dcc.Store(id="loaded_rev"),
])

@app.callback(
    Output('sample_name', 'options'),
    Output('sample_name', 'value'),
    Input('working_directory', 'value'),
    State('sample_name', 'value'),
)
def update_sample_dropdown(directory, current_sample):
    samples = list_samples(directory)
    if current_sample in samples:
        selected = current_sample
    else:
        selected = samples[0] if samples else None
    return sample_options(samples), selected

NEW_NAME_SHOW = {"width": "100%", "maxWidth": "none", "boxSizing": "border-box", "marginTop": "6px"}

@app.callback(
    Output('file_name', 'options'),
    Output('file_name', 'value'),
    Output('new_file_name', 'style'),
    Output('new_file_name', 'value'),
    Input('working_directory', 'value'),
    Input('sample_name', 'value'),
    Input('file_name', 'value'),
    Input('new_file_name', 'n_submit'),
    State('new_file_name', 'value'),
    State('file_name', 'options'),
)
def update_file_dropdown(directory, sample, file_val, _n_submit, new_name, options):
    trigger = ctx.triggered_id
    if trigger == 'file_name':
        # only the text field follows the "+ New file name" entry
        return no_update, no_update, NEW_NAME_SHOW if file_val == NEW_FILE else {"display": "none"}, no_update
    if trigger == 'new_file_name':
        name = os.path.basename((new_name or "").strip())
        if not name:
            raise PreventUpdate
        if not name.endswith(".h5ad"):
            name = os.path.splitext(name)[0] + ".h5ad" if name.endswith(".pkl") else name + ".h5ad"
        files = [o["value"] for o in (options or []) if o["value"] != NEW_FILE]
        if name not in files:
            files.append(name)
        return file_options(files), name, {"display": "none"}, ""
    files = list_data_files(os.path.join(directory, sample)) if directory and sample else []
    selected = file_val if file_val in files else default_file(files)
    return file_options(files), selected, {"display": "none"}, ""

def sample_path(directory, sample, filename):
    if not (directory and sample and filename) or filename == NEW_FILE:
        return None
    return os.path.join(directory, sample, filename)

@app.callback(
    Output("loaded_rev", "data"),
    Input("import_data_button", "n_clicks"),
    State("working_directory", "value"),
    State("sample_name", "value"),
    State("file_name", "value"),
    running=[
        (Output("import_data_button", "style"), IMPORT_BUSY, IMPORT_IDLE),
        (Output("import_data_button", "disabled"), True, False),
        (Output("io_status", "style", allow_duplicate=True), IO_STATUS_ON, IO_STATUS_OFF),
        (Output("io_status_text", "children", allow_duplicate=True), "Loading sample…", ""),
    ],
    prevent_initial_call=True,
)
def import_sample(_n_clicks, working_directory_val, sample, filename):
    global cell_wall_image, cell_segm_image, df, adata, state_dic, drop_down_dic, state_dic_temp, views_ready
    path = sample_path(working_directory_val, sample, filename)
    if not path or not os.path.isfile(path):
        raise PreventUpdate
    cell_wall_image, cell_segm_image, df, adata, state_dic, drop_down_dic, state_dic_temp = prepare_data(path)
    track_ids_highlighted.clear()
    views_ready = False
    renamed = migrate_flower_ids()
    if renamed:
        print("Renamed Flower IDs:", ", ".join(f"{old} -> {new}" for old, new in renamed.items()))
    sync_registry_from_data()
    return time.time()

@app.callback(
    Output("graph_a", "figure", allow_duplicate=True),
    Output("graph_b", "figure", allow_duplicate=True),
    Input("plot_data_button", "n_clicks"),
    State("view_a", "value"),
    State("view_b", "value"),
    running=[
        (Output("plot_data_button", "style"), PLOT_BUSY, PLOT_IDLE),
        (Output("plot_data_button", "disabled"), True, False),
        (Output("io_status", "style", allow_duplicate=True), IO_STATUS_ON, IO_STATUS_OFF),
        (Output("io_status_text", "children", allow_duplicate=True), "Plotting…", ""),
    ],
    prevent_initial_call=True,
)
def plot_loaded_data(_n_clicks, view_a, view_b):
    global views_ready
    if df is None:
        raise PreventUpdate
    build_base_layout()
    views_ready = True
    return view_figure(view_a), view_figure(view_b)

@app.callback(
    Output("graph_a", "figure", allow_duplicate=True),
    Output("graph_b", "figure", allow_duplicate=True),
    Output("selection_info", "children"),
    Input("graph_a", "clickData"),
    Input("graph_a", "selectedData"),
    Input("graph_b", "clickData"),
    Input("graph_b", "selectedData"),
    Input("view_a", "value"),
    Input("view_b", "value"),
    Input("data_rev", "data"),
    Input("point_size", "value"),
    Input("cell_border", "value"),
    Input("remove_highlight", "n_clicks"),
    Input("select_unannotated", "n_clicks"),
    Input("cut_data_button", "n_clicks"),
    Input("rotate", "n_clicks"),
    Input("selection_mode", "data"),
    Input("display_mode", "data"),
    State("brush_radius_px", "value"),
    State("x_min", "value"),
    State("x_max", "value"),
    State("y_min", "value"),
    State("y_max", "value"),
    State("drop-down_rotation", "value"),
    prevent_initial_call=True
)
def update_plot(click_a, selected_a, click_b, selected_b,
                view_a, view_b, data_rev,
                slider_size, border_width,
                rem_highlight, sel_unannotated,
                redraw_signal, rotate_signal,
                mode, shown, brush_radius_px,
                xmin, xmax, ymin, ymax, rotation_angle
                ):
    triggered_id = ctx.triggered_id
    prop = ctx.triggered[0]["prop_id"].rsplit(".", 1)[-1] if ctx.triggered else ""

    global df
    global cell_wall_image
    global cell_segm_image
    global adata
    global state_dic
    global track_ids_highlighted
    global state_dic_temp
    global selection_mode
    global views_ready
    global point_size
    global display_mode
    global cell_border

    if triggered_id == "selection_mode":
        selection_mode = mode
    if triggered_id == "display_mode":
        display_mode = shown["mode"]
    if df is None:
        raise PreventUpdate

    views = {"a": view_a, "b": view_b}
    touched = []      # cells to repaint in both views
    rebuild = ()      # views to redraw from scratch
    zoom = None       # (x range, y range) the redrawn views start with
    dragmode = None

    if triggered_id == "selection_mode":
        dragmode = current_dragmode()

    elif triggered_id in ("graph_a", "graph_b"):
        # a selection in either view is shared, so both views get repainted
        if not selection_mode:
            raise PreventUpdate
        events = {
            "graph_a": {"clickData": click_a, "selectedData": selected_a},
            "graph_b": {"clickData": click_b, "selectedData": selected_b},
        }[triggered_id]
        data = events.get(prop)
        if selection_mode == "lasso" and prop == "selectedData" and data:
            touched = highlight_points_from_selectedData(
                data, track_ids_highlighted,
                point_size * SELECTED_SIZE_FACTOR, HIGHLIGHT_COL, state_dic_temp,
                df, brush_radius_px or 0.0
            )
        elif selection_mode == "click" and prop == "clickData" and data and data.get("points"):
            track_id = event_track(data["points"][0])
            if track_id is None:
                raise PreventUpdate
            touched = [highlight_point({"points": [{"pointIndex": track_id}]}, track_ids_highlighted,
                                       point_size * SELECTED_SIZE_FACTOR, HIGHLIGHT_COL, state_dic_temp)]
        else:
            raise PreventUpdate

    elif triggered_id == "data_rev":
        # annotations changed in the layer boxes
        touched = (data_rev or {}).get("ids") or []

    elif triggered_id == "remove_highlight":
        touched = list(track_ids_highlighted)
        remove_highlighted_point(track_ids_highlighted, state_dic_temp)

    elif triggered_id == "select_unannotated":
        # replaces the selection with every real cell that has no label in view A's layer
        touched = list(track_ids_highlighted)
        remove_highlighted_point(track_ids_highlighted, state_dic_temp)
        new_ids = unannotated_cells(view_a)
        select_cells(new_ids)
        touched = sorted(set(touched) | set(new_ids))

    elif triggered_id == "cell_border":
        cell_border = border_width if border_width is not None else cell_border
        if not cells_active():
            raise PreventUpdate
        touched = list(range(df.shape[0]))

    elif triggered_id == "point_size":
        point_size = slider_size or point_size
        touched = list(range(df.shape[0]))

    elif triggered_id == "cut_data_button":
        df, cell_wall_image, cell_segm_image, adata, state_dic_temp = cut_data(df, cell_wall_image, cell_segm_image, adata, xmin, xmax, ymin, ymax, state_dic, state_dic_temp)
        remove_highlighted_point(track_ids_highlighted, state_dic_temp)  # track_ids are renumbered by the cut
        build_base_layout()
        views_ready = True
        rebuild = ("a", "b")

    elif triggered_id == "rotate":
        cell_wall_image, cell_segm_image, df = rotate_data(cell_wall_image, cell_segm_image, df, theta=rotation_angle)
        build_base_layout()
        views_ready = True
        rebuild = ("a", "b")

    elif triggered_id == "display_mode":
        rebuild = ("a", "b")
        if shown.get("x") and shown.get("y"):
            zoom = (shown["x"], shown["y"])

    elif triggered_id == "view_a":
        rebuild = ("a",)

    elif triggered_id == "view_b":
        rebuild = ("b",)

    return render_views(views, touched, rebuild, dragmode, zoom)

def render_views(views, touched, rebuild=(), dragmode=None, zoom=None):
    """Figure updates for both views plus the selection count."""
    figures = [no_update, no_update]
    if views_ready:
        touched = sorted(set(touched))
        for i, view in enumerate(("a", "b")):
            if view in rebuild:
                figures[i] = view_figure(views[view], zoom)
            elif touched or dragmode:
                figures[i] = patch_view(views[view], touched, dragmode)

    n_selected = len(track_ids_highlighted)
    selection_text = f"{n_selected} cell{'s' if n_selected != 1 else ''} selected" if n_selected else ""
    return figures[0], figures[1], selection_text

# Brush: hovering selects. Hover only reaches the server while Brush is on, and through its own
# callback, so mouse movement can't make Dash drop the result of a click or lasso as outdated.
app.clientside_callback(
    """
    function(hoverA, hoverB, mode) {
        var ev = window.dash_clientside.callback_context.triggered[0];
        var data = ev && ev.value;
        if (mode !== "brush" || !data || !data.points || !data.points.length) {
            return window.dash_clientside.no_update;
        }
        var p = data.points[0];
        return {curveNumber: p.curveNumber, pointIndex: p.pointIndex, x: p.x, y: p.y, t: Date.now()};
    }
    """,
    Output("brush_hover", "data"),
    Input("graph_a", "hoverData"),
    Input("graph_b", "hoverData"),
    State("selection_mode", "data"),
    prevent_initial_call=True,
)

@app.callback(
    Output("graph_a", "figure", allow_duplicate=True),
    Output("graph_b", "figure", allow_duplicate=True),
    Output("selection_info", "children", allow_duplicate=True),
    Input("brush_hover", "data"),
    State("view_a", "value"),
    State("view_b", "value"),
    State("brush_radius_px", "value"),
    prevent_initial_call=True,
)
def brush_select(hover, view_a, view_b, brush_radius_px):
    global last_hover_ts
    if df is None or not hover or selection_mode != "brush":
        raise PreventUpdate
    now = time.time()
    if (now - last_hover_ts) < HOVER_THROTTLE_SEC:
        raise PreventUpdate
    track_id = event_track(hover)
    if track_id is None:
        raise PreventUpdate
    last_hover_ts = now
    touched = highlight_point_with_neighbors(
        {"points": [{"pointIndex": track_id}]}, track_ids_highlighted,
        point_size * SELECTED_SIZE_FACTOR, HIGHLIGHT_COL, state_dic_temp,
        df, brush_radius_px or 0.0
    )
    return render_views({"a": view_a, "b": view_b}, touched)

@app.callback(
    Output("save_info", "children"),
    Input("save_data_button", "n_clicks"),
    State("working_directory", "value"),
    State("sample_name", "value"),
    State("file_name", "value"),
    running=[
        (Output("save_data_button", "disabled"), True, False),
        (Output("io_status", "style", allow_duplicate=True), IO_STATUS_ON, IO_STATUS_OFF),
        (Output("io_status_text", "children", allow_duplicate=True), "Saving and exporting for R…", ""),
    ],
    prevent_initial_call=True,
)
def save_sample(_n_clicks, working_directory_val, sample, filename):
    path = sample_path(working_directory_val, sample, filename)
    if df is None:
        return "Nothing to save: import a sample first."
    if not path:
        return "Choose a file name to save to."
    filename = save_name(filename)
    path = save_name(path)
    save_data(adata, df, state_dic, cell_wall_image, cell_segm_image, path, drop_down_dic)
    exported = export_for_r(adata, os.path.dirname(path), export_prefix(sample, filename))
    return html.Span(f"Saved {filename} and exported {exported[0].rsplit('_cell_wall', 1)[0]}_* for R "
                     f"({time.strftime('%H:%M:%S')})", title="\n".join(exported))

# --- Click/Brush/Lasso buttons: pressing one turns selection on, pressing it again turns it off ---
@app.callback(
    Output('selection_mode', 'data'),
    Output('select_click_mode', 'style'),
    Output('select_brush_mode', 'style'),
    Output('select_lasso_mode', 'style'),
    Input('select_click_mode', 'n_clicks'),
    Input('select_brush_mode', 'n_clicks'),
    Input('select_lasso_mode', 'n_clicks'),
    State('selection_mode', 'data'),
    prevent_initial_call=True
)
def choose_selection_mode(nc_click, nc_brush, nc_lasso, mode):
    clicked = {"select_click_mode": "click", "select_brush_mode": "brush", "select_lasso_mode": "lasso"}[ctx.triggered_id]
    mode = None if mode == clicked else clicked
    return (
        mode,
        BTN_ACTIVE if mode == "click" else BTN_INACTIVE,
        BTN_ACTIVE if mode == "brush" else BTN_INACTIVE,
        BTN_ACTIVE if mode == "lasso" else BTN_INACTIVE,
    )

@app.callback(
    Output("panel_read_write", "style"),
    Output("panel_rotation_cutting", "style"),
    Output("panel_annotation", "style"),
    Output("anno_toolbar", "style"),
    Output("tab_read_write", "style"),
    Output("tab_rotation_cutting", "style"),
    Output("tab_annotation", "style"),
    Output("main_row", "style"),
    Output("menu_column", "style"),
    Input("tab_read_write", "n_clicks"),
    Input("tab_rotation_cutting", "n_clicks"),
    Input("tab_annotation", "n_clicks"),
)
def switch_left_tabs(n_read_write, n_rotation, n_annotation):
    triggered = ctx.triggered_id
    if triggered == "tab_rotation_cutting":
        return PANEL_HIDE, PANEL_SHOW, PANEL_HIDE, PANEL_HIDE, TAB_INACTIVE, TAB_ACTIVE, TAB_INACTIVE, MAIN_SIDE, MENU_SIDE
    if triggered == "tab_annotation":
        return PANEL_HIDE, PANEL_HIDE, PANEL_SHOW, TOOLBAR_SHOW, TAB_INACTIVE, TAB_INACTIVE, TAB_ACTIVE, MAIN_SIDE, MENU_SIDE
    return PANEL_SHOW, PANEL_HIDE, PANEL_HIDE, PANEL_HIDE, TAB_ACTIVE, TAB_INACTIVE, TAB_INACTIVE, MAIN_STACK, MENU_TOP

def _clicked(triggered_id):
    if not ctx.triggered:
        return False
    value = ctx.triggered[0].get("value")
    return bool(value)

def _pattern_state(kind, index):
    for group in ctx.states_list:
        if isinstance(group, list):
            for item in group:
                if item["id"].get("type") == kind and item["id"].get("index") == index:
                    return item.get("value")
    return None

def remove_label(layer_key, value):
    track_ids = []
    if df is not None and value in drop_down_dic.get(layer_key, []):
        track_ids = remove_annotation_val(df, layer_key, value, drop_down_dic, state_dic)
    values = ANNO_LAYERS.get(layer_key, {}).get("values", [])
    if value in values and value not in BUILTIN_VALUES.get(layer_key, set()):
        values.remove(value)
    label_colors.pop((layer_key, value), None)
    return track_ids

def remove_layer(layer_key):
    track_ids = []
    if df is not None and layer_key in drop_down_dic:
        track_ids = remove_annotation_id(df, layer_key, drop_down_dic, state_dic)
    if layer_key not in BUILTIN_LAYERS:
        ANNO_LAYERS.pop(layer_key, None)
    return track_ids

@app.callback(
    Output("anno_boxes", "children"),
    Output("active_label", "data"),
    Output("armed_remove", "data"),
    Output("new_layer", "value"),
    Output("view_a", "options"),
    Output("view_a", "value"),
    Output("view_b", "options"),
    Output("view_b", "value"),
    Output("data_rev", "data"),
    Input("loaded_rev", "data"),
    Input("annotate_enter", "n_clicks"),
    Input("delete_annotation", "n_clicks"),
    Input({"type": "chip", "index": ALL}, "n_clicks"),
    Input({"type": "chip-remove", "index": ALL}, "n_clicks"),
    Input({"type": "layer-remove", "index": ALL}, "n_clicks"),
    Input({"type": "new-label", "index": ALL}, "n_submit"),
    Input("new_layer", "n_submit"),
    State({"type": "new-label", "index": ALL}, "value"),
    State("new_layer", "value"),
    State("active_label", "data"),
    State("armed_remove", "data"),
    State("view_a", "value"),
    State("view_b", "value"),
    prevent_initial_call=True,
)
def edit_annotation_boxes(_loaded, _enter, _delete, _chips, _chip_removes, _layer_removes, _label_submits, _layer_submit,
                          _new_label_values, new_layer_text, active, armed, view_a, view_b):
    triggered = ctx.triggered_id
    if isinstance(triggered, dict) and not _clicked(triggered):
        raise PreventUpdate
    kind = triggered.get("type") if isinstance(triggered, dict) else triggered

    data_rev = no_update
    new_layer_value = no_update
    next_armed = None  # any other action disarms a pending remove

    if kind == "annotate_enter":
        # Enter: annotate the shared selection with the active label
        if df is None or not active or not track_ids_highlighted:
            raise PreventUpdate
        layer_key, value = active["layer"], active["value"]
        track_ids = list(track_ids_highlighted)
        add_annotation(df, layer_key, value, label_color(layer_key, value), state_dic,
                       track_ids_highlighted, drop_down_dic, state_dic_temp)
        data_rev = {"t": time.time(), "ids": track_ids}

    elif kind == "delete_annotation":
        # Del: remove the annotation of the selected cells in the active label's layer (else View A's)
        layer_key = active["layer"] if active else view_a
        if df is None or not track_ids_highlighted or not layer_key:
            raise PreventUpdate
        track_ids = list(track_ids_highlighted)
        remove_annotation_cells(df, layer_key, track_ids, state_dic)
        remove_highlighted_point(track_ids_highlighted, state_dic_temp)
        data_rev = {"t": time.time(), "ids": track_ids}

    elif kind == "chip":
        layer_key, value = box_key(triggered["index"])
        active = {"layer": layer_key, "value": value}

    elif kind in ("chip-remove", "layer-remove"):
        # first click arms the button, second click removes
        if armed != triggered["index"]:
            next_armed = triggered["index"]
        else:
            layer_key, value = box_key(triggered["index"])
            track_ids = remove_label(layer_key, value) if kind == "chip-remove" else remove_layer(layer_key)
            data_rev = {"t": time.time(), "ids": track_ids}

    elif kind == "new-label":
        text = (_pattern_state("new-label", triggered["index"]) or "").strip()
        if not text:
            raise PreventUpdate
        layer_key, _ = box_key(triggered["index"])
        values = ANNO_LAYERS[layer_key]["values"]
        if text not in values:
            values.append(text)
        active = {"layer": layer_key, "value": text}

    elif kind == "new_layer":
        text = (new_layer_text or "").strip()
        if not text:
            raise PreventUpdate
        ensure_annotation_layer(text)
        new_layer_value = ""

    if active and active.get("value") not in ANNO_LAYERS.get(active.get("layer"), {}).get("values", []):
        active = None

    # keep both views on layers that still exist
    layer_keys = list(ANNO_LAYERS)
    next_view_a = view_a if view_a in ANNO_LAYERS else (layer_keys[0] if layer_keys else None)
    next_view_b = view_b if view_b in ANNO_LAYERS else (layer_keys[min(1, len(layer_keys) - 1)] if layer_keys else None)

    return (
        render_boxes(active, next_armed),
        active,
        next_armed,
        new_layer_value,
        view_options(),
        next_view_a if next_view_a != view_a else no_update,
        view_options(),
        next_view_b if next_view_b != view_b else no_update,
        data_rev,
    )

app.clientside_callback(
    """
    function(nClicks) {
        var hidden = (nClicks || 0) % 2 === 1;
        // let both graphs pick up their new width
        setTimeout(function () { window.dispatchEvent(new Event("resize")); }, 50);
        return [hidden ? VIEW_HIDE : VIEW_SHOW, hidden ? "‹ Show B" : "Hide B ›"];
    }
    """.replace("VIEW_HIDE", json.dumps(VIEW_HIDE)).replace("VIEW_SHOW", json.dumps(VIEW_SHOW)),
    Output("panel_view_b", "style"),
    Output("toggle_view_b", "children"),
    Input("toggle_view_b", "n_clicks"),
    prevent_initial_call=True,
)

# the plots change width when the menus move between top and side
app.clientside_callback(
    """
    function() {
        setTimeout(function () { window.dispatchEvent(new Event("resize")); }, 50);
        return window.dash_clientside.no_update;
    }
    """,
    Output("main_row", "title"),
    Input("main_row", "style"),
    prevent_initial_call=True,
)

app.clientside_callback(
    """
    function(nClicks) {
        var cells = (nClicks || 0) % 2 === 0;  // starts in the Cells view
        // pass the current zoom along so the redrawn views keep it
        var shown = {mode: cells ? "cells" : "points"};
        var gd = document.querySelector("#graph_a .js-plotly-plot");
        var fl = gd && gd._fullLayout;
        if (fl && fl.xaxis && !fl.xaxis.autorange && !fl.yaxis.autorange) {
            shown.x = fl.xaxis.range.slice();
            shown.y = fl.yaxis.range.slice();
        }
        return [shown, cells ? "Show points" : "Show cells"];
    }
    """,
    Output("display_mode", "data"),
    Output("toggle_display", "children"),
    Input("toggle_display", "n_clicks"),
    prevent_initial_call=True,
)

app.clientside_callback(
    """
    function(radius, size, border) {
        return ["Brush size " + radius, "Point size " + size, "Cell border " + border];
    }
    """,
    Output("brush_radius_label", "children"),
    Output("point_size_label", "children"),
    Output("cell_border_label", "children"),
    Input("brush_radius_px", "drag_value"),
    Input("point_size", "drag_value"),
    Input("cell_border", "drag_value"),
)

@app.server.route("/ista/cell_lookup")
def serve_cell_lookup():
    """Per-pixel track_ids (int32, row-major) for the hover script in the Cells view."""
    from flask import Response
    if cell_lookup is None:
        return Response(b"", mimetype="application/octet-stream")
    return Response(cell_lookup["pixels"].astype("<i4").tobytes(), mimetype="application/octet-stream")

if __name__ == '__main__':
    app.run(debug=True, port=8051)
