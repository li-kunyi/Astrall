#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def run(command):
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def require_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Expected pipeline output not found: {path}")


def main():
    parser = argparse.ArgumentParser(description="Train 3DGS, preprocess, train semantics, and launch the viewer.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty output directory")
    parser.add_argument("--sam-checkpoint", type=Path, help="Segmentation checkpoint (required in per-scene mode)")
    parser.add_argument("--mode", choices=("per-scene", "feed-forward"), default="per-scene")
    parser.add_argument("--stream", action="store_true", help="Preprocess one image at a time")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--kf-every", type=positive_int, default=1)
    parser.add_argument("--segmentation", choices=("sam", "fastsam"), default="sam")
    parser.add_argument("--resolution", type=int, default=-1, help="Preprocessing image width")
    parser.add_argument("--stage1-iterations", type=positive_int, default=10000)
    parser.add_argument("--block-iterations", type=positive_int, default=30000)
    parser.add_argument("--finetune-iterations", type=positive_int, default=45000)
    parser.add_argument("--num-blocks", type=positive_int, default=16)
    parser.add_argument("--instance-iterations", type=positive_int, default=60000)
    parser.add_argument("--semantic-iterations", type=positive_int, default=10000)
    parser.add_argument("--sh-degree", type=int, default=0)
    parser.add_argument("--appearance-arg", action="append", default=[], help="Extra train_abs.py argument; repeat, e.g. --appearance-arg=--gt_depth --appearance-arg=False")
    parser.add_argument("--semantic-arg", action="append", default=[], help="Extra train_semantic.py argument; repeat for each token")
    parser.add_argument("--chorus-python", help="Python executable in a compatible Chorus environment")
    parser.add_argument("--chorus-checkpoint", help="Chorus checkpoint path or model identifier")
    parser.add_argument("--chorus-block-size", type=positive_int, default=8)
    parser.add_argument("--siglip-model", default="google/siglip2-so400m-patch16-512",
                        help="SigLIP2 model ID or local directory for feed-forward text queries")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not dataset.is_dir():
        parser.error(f"dataset directory not found: {dataset}")
    checkpoint = args.sam_checkpoint.expanduser().resolve() if args.sam_checkpoint else None
    if args.mode == "per-scene" and (checkpoint is None or not checkpoint.is_file()):
        parser.error("per-scene mode requires an existing --sam-checkpoint")
    if args.mode == "feed-forward" and not args.chorus_python:
        parser.error("feed-forward mode requires --chorus-python from a compatible Chorus environment")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"output must be a new or empty directory: {output}")
    if args.start_frame < 0 or (args.end_frame is not None and args.end_frame < args.start_frame):
        parser.error("invalid inclusive frame range")
    if args.sh_degree < 0:
        parser.error("--sh-degree must be non-negative")

    appearance = output / "appearance"
    semantic = output / "semantic"
    gaussian_dir = appearance / "l" / f"ckpt{args.finetune_iterations}"
    instance_dir = semantic / "l" / f"ckpt{args.instance_iterations}"
    attention_dir = semantic / "l" / f"ckpt_attn{args.semantic_iterations}"
    python = sys.executable

    # Train Appearance Model
    run([python, "train_abs.py", "-s", str(dataset), "-m", str(appearance),
         "--sh_degree", str(args.sh_degree), "--iterations", str(args.stage1_iterations),
         "--block_iterations", str(args.block_iterations), "--finetune_iterations", str(args.finetune_iterations),
         "--num_blocks", str(args.num_blocks), *args.appearance_arg])
    
    if args.mode == "feed-forward":
        if not (gaussian_dir / "point_cloud.ply").is_file():
            require_file(gaussian_dir / "gaussians.pth")
        feature_checkpoint = semantic / "gaussians_siglip.pth"
        command = [python, "scripts/feed_forward.py", "--input", str(gaussian_dir),
                   "--output", str(feature_checkpoint), "--chorus-python", args.chorus_python,
                   "--block-size", str(args.chorus_block_size)]
        if args.chorus_checkpoint:
            command.extend(("--checkpoint", args.chorus_checkpoint))
        run(command)
        require_file(feature_checkpoint)
        
        print(f"3DGS: {gaussian_dir}\nFeed-forward checkpoint: {feature_checkpoint}")
        return

    require_file(gaussian_dir / "gaussians.pth")

    # Semantic Preprocess
    preprocess = [python, "preprocessor/run_stream.py" if args.stream else "preprocessor/run.py",
                  "--dataset_path", str(dataset), "--sam_ckpt_path", str(checkpoint),
                  "--segmentation_method", args.segmentation, "--encoder", "clip",
                  "--start-frame", str(args.start_frame), "--kf-every", str(args.kf_every),
                  "--resolution", str(args.resolution)]
    if args.end_frame is not None:
        preprocess.extend(("--end-frame", str(args.end_frame)))
    run(preprocess)

    # Train Semantic Model
    run([python, "train_semantic.py", "-s", str(dataset), "-m", str(semantic),
         "--ckpt_path", str(gaussian_dir), "--sh_degree", str(args.sh_degree),
         "--iterations", str(args.instance_iterations), "--semantic_iterations", str(args.semantic_iterations),
         "--encoder", "clip", *args.semantic_arg])
    require_file(instance_dir / "gaussians.pth")
    require_file(attention_dir / "attn_module.pth")

if __name__ == "__main__":
    main()
