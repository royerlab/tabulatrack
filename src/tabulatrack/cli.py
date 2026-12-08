"""Command line interface: ``tabulatrack graph`` and ``tabulatrack track``."""

import argparse
from collections.abc import Sequence
from dataclasses import replace

PRESETS = ("ctc", "bacteria", "bank")


def _graph(args: argparse.Namespace) -> None:
    from tabulatrack import io

    if args.ctc is not None:
        if args.labels or args.images or args.tracks:
            raise SystemExit("--ctc takes no LABELS, IMAGES or --tracks")
        out = io.from_ctc(args.ctc, args.out, overwrite=args.overwrite)
    elif args.labels is None or args.images is None:
        raise SystemExit("give LABELS and IMAGES, or --ctc SEQ_DIR")
    elif args.tracks is not None:
        out = io.from_tracks(
            args.labels, args.images, args.tracks, args.out, overwrite=args.overwrite
        )
    else:
        out = io.candidate_graph(
            args.labels, args.images, args.out, overwrite=args.overwrite
        )
    print(f"wrote {out}")


def _track(args: argparse.Namespace) -> None:
    from tabulatrack import TrackerConfig, track
    from tabulatrack.bank import load_bank
    from tabulatrack.io import save_tracks

    context: list = list(args.context or [])
    if args.bank is not None:
        context.insert(0, load_bank(args.bank))
    if not context:
        raise SystemExit("give --context CTX.geff (one or more) and/or --bank")
    preset = args.config or ("bank" if args.bank and not args.context else "ctc")
    cfg = getattr(TrackerConfig, preset)()
    if args.device is not None:
        cfg = replace(cfg, device=args.device)
    solution = track(args.movie, context, cfg, images=args.images)
    out = save_tracks(solution, args.out, ctc=args.ctc_out, overwrite=args.overwrite)
    print(f"wrote {out}")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tabulatrack",
        description="Few-shot cell tracking with a tabular foundation model.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser(
        "graph",
        help="build a candidate or context graph (GEFF)",
        description=(
            "Movie to track: LABELS IMAGES -o movie.geff. Context from a CTC training "
            "sequence: --ctc SEQ_DIR -o ctx.geff. Context from your own tracks: LABELS "
            "IMAGES --tracks TRACKS.geff -o ctx.geff."
        ),
    )
    g.add_argument("labels", nargs="?", help="segmentation (TIFF, folder or Zarr)")
    g.add_argument("images", nargs="?", help="raw images (TIFF, folder or Zarr)")
    g.add_argument("--ctc", metavar="SEQ_DIR", help="CTC training sequence folder")
    g.add_argument("--tracks", help="own tracks (GEFF with a mask per cell)")
    g.add_argument("-o", "--out", required=True, help="output GEFF")
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=_graph)

    t = sub.add_parser("track", help="track a movie")
    t.add_argument("movie", help="candidate graph of the movie (GEFF)")
    t.add_argument("--context", nargs="+", metavar="CTX", help="context GEFF(s)")
    t.add_argument(
        "--bank",
        nargs="?",
        const="ctc",
        metavar="NAME",
        help="add a context bank (default: ctc)",
    )
    t.add_argument(
        "--config",
        choices=PRESETS,
        help="preset (default: bank with only --bank, else ctc)",
    )
    t.add_argument("--device", help="torch device, e.g. cuda or cpu")
    t.add_argument("--images", help="raw images, if moved since the graph was built")
    t.add_argument("-o", "--out", required=True, help="output GEFF or CTC folder")
    t.add_argument("--ctc-out", action="store_true", help="write a CTC result folder")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=_track)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Run the ``tabulatrack`` command."""
    args = _parser().parse_args(argv)
    args.func(args)
