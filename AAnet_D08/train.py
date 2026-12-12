"""Train or evaluate D08 crosssham on the rebuilt ship ReID datasets."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/home/ydx/data1")
PRETRAINED = ROOT / "weights/regnet_y_1_6gf-b11a554e.pth"
DATASETS = ("CMshipReID", "ship_datasets", "ShipReID-2400", "VesslReID", "warship")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action, description in (
        ("smoke", "Exercise training, both loss schedules and weight export"),
        ("train", "Run smoke and complete the fixed 100-epoch training"),
        ("evaluate", "Evaluate an image-only D08 checkpoint"),
    ):
        sub = commands.add_parser(action, help=description)
        choices = DATASETS if action == "evaluate" else (*DATASETS, "all")
        sub.add_argument("--dataset", choices=choices, required=True)
        sub.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
        sub.add_argument("--output-root", type=Path, default=ROOT / "runs_crosssham")
        if action == "evaluate":
            sub.add_argument("--checkpoint", type=Path, help="Defaults to this dataset's model_final.pth")
            sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        else:
            sub.add_argument("--materials-dir", type=Path, default=ROOT / "materials")
    return parser


def main():
    args = options().parse_args()
    import engine
    from run_state import output_lock
    data = args.data_root.resolve()
    output = args.output_root.resolve()
    if args.action == "evaluate":
        checkpoint = args.checkpoint or (output / args.dataset / "full/model_final.pth")
        metrics = engine.evaluate_checkpoint(checkpoint, args.dataset, data, device=args.device)
        print(json.dumps(metrics, indent=2, allow_nan=False))
        return 0

    materials = args.materials_dir.resolve()
    if any(output == p or p in output.parents for p in (data, materials, PRETRAINED.parent, ROOT/"model", ROOT/"data")):
        raise ValueError("Choose an output directory outside image, material and model directories")
    datasets = DATASETS if args.dataset == "all" else (args.dataset,)
    failures = []
    with output_lock(output):
        for dataset in datasets:
            try:
                modes = ("smoke", "full") if args.action == "train" else ("smoke",)
                for mode in modes:
                    print(f"D08 crosssham {dataset} {mode}", flush=True)
                    leaf = output / dataset / mode
                    engine.run(dataset, data, PRETRAINED, leaf, smoke=mode == "smoke",
                               materials_dir=materials)
            except Exception as exc:
                if len(datasets) == 1:
                    raise
                import traceback
                failures.append(dataset)
                print(f"FAILED {dataset}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
    if failures:
        print("Failed datasets:", ", ".join(failures), file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
