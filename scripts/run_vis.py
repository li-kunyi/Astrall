#!/usr/bin/env python3
import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run(command):
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def resolve_file(parser, path, names, option):
    path = path.expanduser().resolve()
    if path.is_file():
        return path
    if path.is_dir():
        matches = [path / name for name in names if (path / name).is_file()]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            parser.error(f"{option} contains multiple matching files; specify the file directly: {path}")
    parser.error(f"{option} must be a file or directory containing {', '.join(names)}: {path}")


def main():
    parser = argparse.ArgumentParser(description="Launch the Gaussian language-feature viewer.")
    parser.add_argument("--mode", choices=("per-scene", "feed-forward"), default="per-scene")
    parser.add_argument("--gaussian_dir", "--gaussian-dir", type=Path, required=True,
                        help="Directory containing gaussians.pth, or the checkpoint file")
    parser.add_argument("--language_feature_dir", "--language-feature-dir", type=Path,
                        help="Feed-forward per-Gaussian language feature directory or file")
    parser.add_argument("--mlp_dir", "--mlp-dir", type=Path,
                        help="Per-scene directory containing mlp.pth, or the file")
    parser.add_argument("--attn_dir", "--attn-dir", type=Path,
                        help="Per-scene directory containing attn_module.pth, or the file")
    parser.add_argument("--encoder", type=str.lower, choices=("clip", "siglip"),
                        help="Text encoder (default: clip for per-scene, siglip for feed-forward)")
    parser.add_argument("--encoder-checkpoint", "--encoder_checkpoint",
                        help="CLIP weights file or SigLIP model ID/local directory")
    args = parser.parse_args()

    gaussian = resolve_file(parser, args.gaussian_dir, ("gaussians.pth", "gaussian.pth"), "--gaussian_dir")
    command = [sys.executable, "-m", "vis.interactive_feature_viewer.app",
               "--mode", args.mode, "--gaussian-checkpoint", str(gaussian)]
    if args.mode == "feed-forward":
        if args.language_feature_dir is None:
            parser.error("feed-forward mode requires --language_feature_dir")
        if args.mlp_dir is not None or args.attn_dir is not None:
            parser.error("--mlp_dir and --attn_dir are only used in per-scene mode")
        features = resolve_file(
            parser, args.language_feature_dir,
            ("lang_feat.pth", "lang_feat.pt", "gaussians_lang_feat.pth", "gaussians_lang_feat.pt"),
            "--language_feature_dir",
        )
        command.extend(("--language-feature-checkpoint", str(features)))
    else:
        if args.mlp_dir is None or args.attn_dir is None:
            parser.error("per-scene mode requires --mlp_dir and --attn_dir")
        if args.language_feature_dir is not None:
            parser.error("--language_feature_dir is only used in feed-forward mode")
        mlp = resolve_file(parser, args.mlp_dir, ("mlp.pth",), "--mlp_dir")
        attention = resolve_file(parser, args.attn_dir, ("attn_module.pth",), "--attn_dir")
        if mlp.name != "mlp.pth" or attention.name != "attn_module.pth":
            parser.error("per-scene checkpoint files must be named mlp.pth and attn_module.pth")
        command.extend(("--mlp-checkpoint", str(mlp.parent),
                        "--attention-checkpoint", str(attention.parent)))
    command.extend(("--encoder", args.encoder or ("siglip" if args.mode == "feed-forward" else "clip")))
    if args.encoder_checkpoint:
        command.extend(("--encoder-checkpoint", args.encoder_checkpoint))
    run(command)


if __name__ == "__main__":
    main()
