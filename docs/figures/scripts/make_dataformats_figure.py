"""Draw docs/figures/data_formats.png: from your data to the two graphs to tracks.

Run: ``python docs/figures/scripts/make_dataformats_figure.py`` (writes docs/figures).
The committed figures use Nimbus Sans (Linux); elsewhere the text falls back to DejaVu
Sans and the figures come out slightly different.

Two colours carry the data: yellow is the context (labelled links), purple is the
movie to track, from the input files through the rows of the table to the saved
tracks. Grey tags on the arrows are functions. A second version,
``data_formats_examples.png``, marks which example (00-03) covers each input and
output.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT_DIR = Path(__file__).parents[1]  # docs/figures
plt.rcParams["font.family"] = ["Nimbus Sans", "DejaVu Sans"]
CTX, CTX_DARK, CTX_TXT = "#f9efc8", "#ecd47c", "#8a6d0b"
MOVIE, MOVIE_DARK, MOVIE_TXT = "#e8e3fa", "#b7a6f2", "#5a4fa0"
FUNC, EDGE, NOTE = "#dcdcdc", "#555555", "#666666"
MONO = {"family": "DejaVu Sans Mono", "size": 8}
LW = 1.2


def rbox(ax, x, y, w, h, color, ec="none", z=1):
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.8",
            fc=color,
            ec=ec,
            lw=1,
            zorder=z,
        )
    )


def data(ax, x, y, w, h, text, color, sub=None, bold=False):
    """A data box: a file, a folder or an array."""
    rbox(ax, x, y, w, h, color)
    dy = 0.9 if sub else 0
    weight = "bold" if bold else "normal"
    ax.text(x, y + dy, text, ha="center", va="center", fontsize=10, weight=weight)
    if sub:
        ax.text(x, y - 1.3, sub, ha="center", va="center", color="#444444", **MONO)


def func(ax, x, y, name):
    """A function tag, drawn on top of an arrow."""
    w = 0.95 * len(name) + 2
    rbox(ax, x, y, w, 3, FUNC, z=8)
    ax.text(x, y, name, ha="center", va="center", zorder=9, **MONO)


def arrow(ax, a, b):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=12,
            lw=LW,
            color=EDGE,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )


def one_of(ax, x0, ys, xbus, target):
    """Join the alternatives at ``ys`` into one arrow, through an 'or' node."""
    for y in ys:
        ax.plot([x0, xbus], [y, y], color=EDGE, lw=LW, solid_capstyle="butt")
    ax.plot([xbus, xbus], [min(ys), max(ys)], color=EDGE, lw=LW)
    ax.add_patch(Circle((xbus, target[1]), 1.5, fc="white", ec=EDGE, lw=LW, zorder=6))
    ax.text(xbus, target[1], "or", ha="center", va="center", fontsize=7.5, zorder=7)
    arrow(ax, (xbus + 1.5, target[1]), target)


def table(ax, x, top):
    """The table the model sees: context rows (labelled) above query rows."""
    rh, cw, pw, sw = 2.2, 3.6, 4.6, 2.2
    feats = [
        ("1.2", "2.0", "3.5", "0.1"),
        ("1.8", "4.5", "2.7", "3.3"),
        ("0.7", "0.6", "4.9", "9.3"),
        ("3.5", "1.4", "1.7", "4.1"),
        ("1.1", "1.7", "7.2", "1.9"),
        ("8.2", "5.7", "9.5", "4.9"),
        ("3.3", "8.1", "0.5", "2.6"),
        ("4.6", "0.9", "6.4", "7.0"),
    ]
    labels = ["1", "0", "0", "1", "0", "?", "?", "?"]
    n_ctx, ncol = 5, 5
    fw = ncol * cw

    def cell(cx, cy, w, fc, text, **kw):
        ax.add_patch(Rectangle((cx, cy), w, rh, fc=fc, ec="white", lw=1, zorder=2))
        kw = {"fontsize": 7.5, **kw}
        ax.text(
            cx + w / 2,
            cy + rh / 2 - 0.05,
            text,
            ha="center",
            va="center",
            zorder=3,
            **kw,
        )

    cell(x, top - rh, fw, "#ececec", "edge features (62)", fontsize=8)
    cell(x + fw, top - rh, pw, "#ececec", r"$p_\mathrm{edge}$", fontsize=8)
    for i, (row, lab) in enumerate(zip(feats, labels, strict=True)):
        y = top - (i + 2) * rh
        ctx = i < n_ctx
        fill = CTX if ctx else MOVIE
        for j, v in enumerate((*row, "...")):
            cell(x + j * cw, y, cw, fill, v)
        if ctx:
            color = "#3a9a4a" if lab == "1" else "#d9534f"
            cell(x + fw, y, pw, fill, lab, color=color, weight="bold")
        else:
            cell(x + fw, y, pw, MOVIE_DARK, lab, weight="bold")
    # the two row groups, in the colours of the two graphs
    n_qry = len(feats) - n_ctx
    y_ctx = top - (n_ctx + 1) * rh
    y_qry = top - (len(feats) + 1) * rh
    for y0, h, color, name in (
        (y_ctx, n_ctx * rh, CTX_DARK, "context"),
        (y_qry, n_qry * rh, MOVIE_DARK, "query"),
    ):
        ax.add_patch(
            Rectangle((x - sw, y0), sw, h, fc=color, ec="white", lw=1, zorder=2)
        )
        ax.text(
            x - sw / 2,
            y0 + h / 2,
            name,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.5,
            zorder=3,
        )
    return {
        "left": x - sw,
        "right": x + fw + pw,
        "ctx_y": y_ctx + n_ctx * rh / 2,
        "qry_y": y_qry + n_qry * rh / 2,
        "bottom": y_qry,
    }


def tracks(ax, x, y, w, h):
    """A small lineage: two tracks and one division."""
    xs = [x + w * k / 4 for k in range(5)]
    rows = [y + h / 2, y + h / 6, y - h / 4]

    def line(px, py, color):
        ax.plot(px, py, color=color, lw=2.2, zorder=3, solid_capstyle="round")
        ax.scatter(px, py, s=22, color=color, ec="#444444", lw=0.6, zorder=4)

    line(xs, [rows[0]] * 5, "#4c78a8")
    line(xs, [rows[1]] * 5, "#59a14f")
    up, down = rows[2] + h / 8, rows[2] - h / 8
    line([xs[1], xs[2], xs[3], xs[4]], [rows[2], up, up, up], "#e15759")
    line([xs[1], xs[2], xs[3], xs[4]], [rows[2], down, down, down], "#b07aa1")
    line(xs[:2], [rows[2]] * 2, "#f28e2b")


def chips(ax, x, y, names, side):
    """Example numbers in a row, left of x (side=-1) or right of x (side=1)."""
    order = list(reversed(names)) if side < 0 else names
    for k, name in enumerate(order):
        cx = x + side * (1.9 + 3.3 * k)
        rbox(ax, cx, y, 2.9, 2, "#4a4a4a", z=10)
        ax.text(
            cx,
            y - 0.05,
            name,
            ha="center",
            va="center",
            color="white",
            fontsize=7,
            weight="bold",
            zorder=11,
        )


# which example uses which input and output (examples/raw/NN_*.py)
EXAMPLES = {
    "ctc": ["00", "01", "02"],
    "tracks": ["00"],
    "bank": ["02", "03"],
    "folder": ["00", "01", "02"],
    "tiff": ["00"],
    "zarr": ["00"],
    "array": ["00", "03"],
    "geff": ["00", "01", "02", "03"],
    "res": ["00", "01", "03"],
}


def draw(out: Path, examples: bool) -> None:
    x0, x1 = (-11.5, 178) if examples else (-1.5, 164.5)
    fig = plt.figure(figsize=((x1 - x0) / 10, 6.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x0, x1)
    ax.set_ylim(2, 62)
    ax.axis("off")

    for x, t in (
        (13, "your data"),
        (60, "graphs (GEFF)"),
        (101, "track"),
        (154.5, "saved"),
    ):
        ax.text(x, 59.5, t, ha="center", fontsize=12, color="#333333")

    # context: one of three sources, each with its own function
    ax.text(
        1, 55.8, "context: labelled links", fontsize=10, color=CTX_TXT, weight="bold"
    )
    ctx = [
        ("a CTC training sequence", "data/.../01, 01_GT/", "from_ctc()"),
        ("your own tracks", "tracks.geff (with masks)", "from_tracks()"),
        ("the CTC context bank", "downloaded once", "load_bank()"),
    ]
    ys = [51, 45, 39]
    for (t, s, f), y, key in zip(ctx, ys, ("ctc", "tracks", "bank"), strict=True):
        data(ax, 13, y, 24, 5, t, CTX, s)
        func(ax, 35, y, f)
        if examples:
            chips(ax, 1, y, EXAMPLES[key], -1)
    one_of(ax, 25, ys, 45.5, (50, 45))
    data(ax, 60, 45, 20, 8, "context graph", CTX, "ctx.geff", bold=True)
    ax.text(
        60,
        39.8,
        "links labelled true / false",
        ha="center",
        fontsize=8.5,
        color=NOTE,
        style="italic",
    )

    # movie to track: one of four formats, one function
    ax.text(
        1,
        28.8,
        "movie to track: segmentation + raw images",
        fontsize=10,
        color=MOVIE_TXT,
        weight="bold",
    )
    movie = [
        ("folders, one TIFF per frame", "labels_dir/, images_dir/"),
        ("TIFF stacks", "labels.tif, images.tif"),
        ("Zarr / OME-Zarr", "labels.zarr, images.zarr"),
        ("array in memory", "labels = np.ndarray"),
    ]
    ys = [24, 18, 12, 6]
    keys = ("folder", "tiff", "zarr", "array")
    for (t, s), y, key in zip(movie, ys, keys, strict=True):
        data(ax, 13, y, 24, 5, t, MOVIE, s)
        if examples:
            chips(ax, 1, y, EXAMPLES[key], -1)
    one_of(ax, 25, ys, 28, (50, 15))
    func(ax, 39.5, 15, "candidate_graph()")
    data(ax, 60, 15, 20, 8, "candidate graph", MOVIE, "movie.geff", bold=True)
    ax.text(
        60,
        9.8,
        "links unlabelled",
        ha="center",
        fontsize=8.5,
        color=NOTE,
        style="italic",
    )

    # track(): the model scores the query rows from the context rows, the ILP
    # turns the scores into tracks
    rbox(ax, 101, 30.5, 50, 31, "white", ec="#c8c8c8")
    func(ax, 101, 46, "track(candidate, context)")
    ax.text(94.1, 41.6, "tabular foundation model", ha="center", fontsize=9)
    t = table(ax, 82.5, 40.2)
    ax.text(
        94.1,
        t["bottom"] - 2,
        "one row per link",
        ha="center",
        fontsize=8.5,
        color=NOTE,
        style="italic",
    )
    arrow(ax, (70, 45), (t["left"], t["ctx_y"]))
    arrow(ax, (70, 15), (t["left"], t["qry_y"]))
    arrow(ax, (t["right"] + 1, 29), (110.5, 29))
    ax.text((t["right"] + 111.5) / 2, 30.4, "ILP", ha="center", fontsize=9)
    tracks(ax, 112.5, 29, 10.5, 9)
    ax.text(117.75, 35.6, "tracks", ha="center", fontsize=10, weight="bold")

    # saved: the tracks of the movie, as GEFF or a CTC result folder
    ax.plot([126, 143], [30, 30], color=EDGE, lw=LW)
    ax.plot([143, 143], [27, 33], color=EDGE, lw=LW)
    for y in (27, 33):
        arrow(ax, (143, y), (146, y))
    func(ax, 134.5, 30, "save_tracks()")
    data(ax, 154.5, 33, 17, 5, "tracks.geff", MOVIE, "GEFF")
    data(ax, 154.5, 27, 17, 5, "RES/ folder", MOVIE, "CTC format")

    if examples:
        chips(ax, 163, 33, EXAMPLES["geff"], 1)
        chips(ax, 163, 27, EXAMPLES["res"], 1)
        rbox(ax, 128.5, 6, 3, 2, "#4a4a4a")
        ax.text(
            128.5,
            5.95,
            "00",
            ha="center",
            va="center",
            color="white",
            fontsize=7,
            weight="bold",
        )
        ax.text(
            131,
            6,
            "example that uses this input or output",
            va="center",
            fontsize=8.5,
            color=NOTE,
        )

    ax.set_aspect("equal")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    draw(OUT_DIR / "data_formats.png", examples=False)
    draw(OUT_DIR / "data_formats_examples.png", examples=True)


if __name__ == "__main__":
    main()
