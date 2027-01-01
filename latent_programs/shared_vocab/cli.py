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
        source = bind_source(source, latent, report["entities"])
    scene = report["scene"]
    rgb = signal(scene)
    grid = {"tokens": encode(rgb[None], book())[0].tolist()}
    out.mkdir(exist_ok=True, parents=True)
    for name, data in [
        ("latent", latent),
        ("entities", report["entities"]),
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


def from_photo(photo, out, lib=None, *, evidence=False, proposals=False, detail=False):
    lib = lib or Library()
    latent, meta = Observer(lib).encode(
        read_image(photo),
        evidence=evidence,
        include_unverified=proposals,
        detail=detail,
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
        "--overlay", type=Path, help="Write a numbered PNG of measured regions."
    )
    gaps = modes.add_parser(
        "unmapped", help="Export the unclaimed pixels of an encoding for inspection."
    )
    gaps.add_argument("latent", type=Path)
    gaps.add_argument("photo", type=Path)
    gaps.add_argument("out", type=Path)
    edit = modes.add_parser(
        "edit", help="Address a subject, panel, repeat or boundary by ID or name."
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
            p.add_argument(
                "--detail",
                action="store_true",
                help="Fit an appearance reconstruction instead of the bounded structural code.",
            )
            p.add_argument(
                "--proposals",
                action="store_true",
                help="Also render unverified tag-and-shape proposals.",
            )
            p.add_argument(
                "--evidence",
                action="store_true",
                help="Include independent whole-frame top-five hypotheses in decisions.json.",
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
