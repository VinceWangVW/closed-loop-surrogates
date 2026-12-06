"""Copy the paper figures used in the README."""

from argparse import ArgumentParser
from pathlib import Path
import shutil


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--png-input", type=Path, default=Path("build/paper/figures/png"))
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(("overview", "mechanism", "prediction", "mitigation"), 1):
        shutil.copyfile(args.png_input / f"{name}.png", args.out / f"figure-{idx}.png")


if __name__ == "__main__":
    main()
