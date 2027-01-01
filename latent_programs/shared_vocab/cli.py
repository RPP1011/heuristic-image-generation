"""Write compact JSON, expand it through the shared dictionary and decode once."""

import argparse
import json
from pathlib import Path

from PIL import Image

from codec import encode
from confluence.code import book, decode
from tabby.program import signal

from .catalog import DEFAULT, compact, summary
from .grounding import bind_source, check_source, locate, read_source
from .library import Library
from .observe import Observer, read_image


def save(out, lib, latent, *, plan=None, decisions=None, source=None):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory")
    report = lib.describe(latent)
    if decisions and "source" in decisions:
        decisions = dict(decisions)
        source = decisions.pop("source")
        check_source(source, latent)
    if source is not None:
        if latent.get("structure", {}).get("views"):
            from .grounding import project_views

            project_views(source, report)
        source = bind_source(source, latent, report["entities"])
    scene = report["scene"]
    rgb = signal(scene)
    grid = {"tokens": encode(rgb[None], book())[0].tolist()}
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [
        ("latent", latent),
        (
            "entities",
            [
                {k: v for k, v in row.items() if k != "evidence"}
                for row in source["entities"]
            ]
            if source
            else report["entities"],
        ),
        ("source", source),
        ("plan", plan),
        ("decisions", decisions),
    ]:
        if data is not None:
            (out / (name + ".json")).write_text(
                json.dumps(data, indent=2, allow_nan=False) + "\n"
            )
    (out / "scene.json").write_text(compact(scene) + "\n")
    (out / "tokens.json").write_text(compact(grid) + "\n")
    Image.fromarray(rgb.round().astype("uint8")).save(out / "direct.png")
    Image.fromarray(decode(grid)).save(out / "decoded.png")


def from_photo(
    photo, out, lib=None, *, evidence=False, proposals=False, detail=False, parts=0
):
    lib = lib or Library()
    latent, meta = Observer(lib).encode(
        read_image(photo),
        evidence=evidence,
        include_unverified=proposals,
        detail=detail,
        parts=parts,
    )
    save(out, lib, latent, decisions=meta)
    return {"decision": meta["decision"], **latent}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--catalog", type=Path, default=DEFAULT)
    modes = cli.add_subparsers(dest="mode", required=True)
    modes.add_parser("list")
    modes.add_parser("roles", help="List allowed role names and their synonyms.")
    names = modes.add_parser(
        "names", help="List addressable entities in an existing latent."
    )
    names.add_argument("latent", type=Path)
    where = modes.add_parser(
        "locate", help="Find the original photo evidence for one name or all entities."
    )
    where.add_argument("latent", type=Path)
    where.add_argument("selector", nargs="?")
    where.add_argument(
        "--photo", type=Path, help="Original RGB input for a diagnostic overlay."
    )
    where.add_argument(
        "--overlay", type=Path, help="Mark the input evidence of one or more entities."
    )
    gaps = modes.add_parser(
        "unmapped", help="Export the unclaimed pixels of an encoding for inspection."
    )
    gaps.add_argument("latent", type=Path)
    gaps.add_argument("photo", type=Path)
    gaps.add_argument("out", type=Path)
    pixel = modes.add_parser(
        "pixel", help="Trace a 256-square output pixel through geometry and codec."
    )
    pixel.add_argument("latent", type=Path)
    pixel.add_argument("x", type=int)
    pixel.add_argument("y", type=int)
    select = modes.add_parser(
        "select", help="Select physical frames or load reviewed, attached outlines."
    )
    select.add_argument("photo", type=Path)
    select.add_argument("out", type=Path)
    selection = select.add_mutually_exclusive_group()
    selection.add_argument(
        "--rules",
        action="store_true",
        help="Trace room and part rules directly from RGB.",
    )
    selection.add_argument(
        "--guide", type=Path, help="Explicit, photo-specific reviewed part geometry."
    )
    parts = modes.add_parser(
        "parts",
        help="Find supported faces in the unclaimed area of a structural encoding.",
    )
    parts.add_argument("latent", type=Path)
    parts.add_argument("photo", type=Path)
    parts.add_argument("out", type=Path)
    parts.add_argument("--budget", type=int, default=128)
    edit = modes.add_parser(
        "edit",
        help="Address a subject, surface, panel, repeat or boundary by ID or name.",
    )
    edit.add_argument("latent", type=Path)
    edit.add_argument("selector")
    edit.add_argument("out", type=Path)
    edit.add_argument("--role", help="Assign a role ID. Use 'unknown' to clear it.")
    edit.add_argument("--move", nargs=2, metavar=("DX", "DY"), type=int)
    edit.add_argument("--count", type=int, help="Set the number of repeated edges.")
    for cmd, source in [("plan", "prompt"), ("encode", "photo"), ("render", "latent")]:
        p = modes.add_parser(cmd)
        p.add_argument(source, type=str if cmd == "plan" else Path)
        p.add_argument("out", type=Path)
        if cmd == "plan":
            p.add_argument(
                "--planner",
                choices=["adaptive", "iterative", "single", "baseline"],
                default="adaptive",
            )
            p.add_argument("--seed", type=int, default=2)
        if cmd == "encode":
            choice = p.add_mutually_exclusive_group()
            choice.add_argument(
                "--parts",
                type=int,
                metavar="BUDGET",
                default=0,
                help="Fit supported surfaces with 2 to 256 cells.",
            )
            choice.add_argument(
                "--detail",
                action="store_true",
                help="Fit an appearance reconstruction instead of the bounded structural code.",
            )
            p.add_argument(
                "--proposals",
                action="store_true",
                help="Also render unverified shape-and-color proposals.",
            )
            p.add_argument(
                "--evidence",
                action="store_true",
                help="Report visible extent and source paths of detected labels even on plain backgrounds.",
            )
    args = cli.parse_args()
    lib = Library(args.catalog)
    if args.mode == "list":
        print(json.dumps(summary(lib.data), indent=2))
        for name, c in lib.concepts.items():
            print(name, ", ".join(c["variants"]))
        return
    try:
        if args.mode == "roles":
            result = lib.roles()
        elif args.mode == "names":
            result = lib.describe(json.loads(args.latent.read_bytes()))["entities"]
        elif args.mode == "locate":
            result = locate(args.latent, lib, args.selector)
            if args.photo or args.overlay:
                from .overlay import chart

                if not (args.photo and args.overlay):
                    cli.error("Specify both --photo and --overlay")
                diagram = chart(result, args.photo)
                with args.overlay.open("xb") as output:
                    diagram.save(output, format="PNG")
        elif args.mode == "unmapped":
            from .residual import export_residual

            result = export_residual(
                locate(args.latent, lib), read_image(args.photo), args.out
            )
        elif args.mode == "pixel":
            from .pixel import trace_pixel

            result = trace_pixel(
                lib.describe(json.loads(args.latent.read_bytes())), args.x, args.y
            )
        elif args.mode == "select":
            from .frames import outline_encoding

            guide = json.loads(args.guide.read_bytes()) if args.guide else None
            result, source = outline_encoding(
                read_image(args.photo), lib.version, guide, rules=args.rules
            )
            save(args.out, lib, result, source=source)
        elif args.mode == "parts":
            from .faces import attach

            result = json.loads(args.latent.read_bytes())
            source = read_source(args.latent, result)
            if source is None:
                raise ValueError("Need latent.json with original source measurements")
            attach(read_image(args.photo), result, source, args.budget)
            save(args.out, lib, result, source=source)
        elif args.mode == "edit":
            old = json.loads(args.latent.read_bytes())
            edits = {
                k: v
                for k in ("role", "move", "count")
                if (v := getattr(args, k)) is not None
            }
            if edits.get("role") == "unknown":
                edits["role"] = None
            result = lib.edit(old, args.selector, **edits)
            save(args.out, lib, result, source=read_source(args.latent, old))
        elif args.mode == "encode":
            result = from_photo(
                args.photo,
                args.out,
                lib,
                evidence=args.evidence,
                proposals=args.proposals,
                detail=args.detail,
                parts=args.parts,
            )
        elif args.mode == "plan":
            spec = lib.plan(args.prompt, args.seed, planner=args.planner)
            result = spec["latent"]
            save(args.out, lib, result, plan=spec)
        else:
            result = json.loads(args.latent.read_bytes())
            save(args.out, lib, result)
    except (ValueError, OSError) as error:
        cli.error(str(error))
    print(json.dumps(result, indent=2))
