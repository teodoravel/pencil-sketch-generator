"""Command line version.

Examples:
    python sketch.py photo.jpg
    python sketch.py photo.jpg -o drawing.png --color
    python sketch.py my_photos/ -o results/ --steps
"""

import argparse
import os
import time

from pencil.pipeline import Settings, make_sketch
from pencil.utils import load_image, save_image

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


def find_images(inputs):
    files = []
    for item in inputs:
        if os.path.isdir(item):
            for name in sorted(os.listdir(item)):
                if name.lower().endswith(IMAGE_TYPES):
                    files.append(os.path.join(item, name))
        else:
            files.append(item)
    return files


def main():
    parser = argparse.ArgumentParser(description="Turn photos into pencil sketches.")
    parser.add_argument("inputs", nargs="+", help="image files or folders with images")
    parser.add_argument("-o", "--output", default="results",
                        help="output folder, or a file name when there is one input (default: results)")
    parser.add_argument("--size", type=int, default=1200, help="longer side of the result in pixels")
    parser.add_argument("--lines", type=float, default=0.8, help="darkness of the outlines, 0 to 1")
    parser.add_argument("--line-width", type=float, default=1.0, help="thickness of the outlines, 1 is normal")
    parser.add_argument("--shading", type=float, default=1.0, help="amount of strokes, 0 to 2")
    parser.add_argument("--length", type=float, default=1.0, help="stroke length, 1 is normal")
    parser.add_argument("--color", action="store_true", help="colored pencil instead of graphite")
    parser.add_argument("--no-paper", action="store_true", help="plain white paper")
    parser.add_argument("--seed", type=int, default=1, help="random seed for the strokes")
    parser.add_argument("--steps", action="store_true", help="also save the image after every step")
    args = parser.parse_args()

    settings = Settings(max_side=args.size, lines=args.lines, line_width=args.line_width,
                        shading=args.shading, stroke_length=args.length, paper=not args.no_paper,
                        color=args.color, seed=args.seed)

    files = find_images(args.inputs)
    if not files:
        print("No images found.")
        return

    single_file = len(files) == 1 and args.output.lower().endswith(IMAGE_TYPES)
    out_dir = os.path.dirname(args.output) if single_file else args.output
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for path in files:
        name = os.path.splitext(os.path.basename(path))[0]
        start = time.time()
        photo = load_image(path, settings.max_side)
        sketch, steps = make_sketch(photo, settings, keep_steps=args.steps)
        target = args.output if single_file else os.path.join(out_dir, name + "_sketch.png")
        save_image(target, sketch)
        if args.steps:
            step_dir = os.path.join(out_dir or ".", name + "_steps")
            os.makedirs(step_dir, exist_ok=True)
            for step_name, img in steps.items():
                save_image(os.path.join(step_dir, step_name + ".png"), img)
        print(f"{path} -> {target} ({time.time() - start:.1f} s)")


if __name__ == "__main__":
    main()
