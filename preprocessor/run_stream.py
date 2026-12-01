import argparse
import os

import cv2
import torch
from tqdm import tqdm
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from feature_extractor import FeatureExtractor

if __package__:
    from .frame_range import select_frame_range
    from .segmentation_output import segmentation_output_exists
else:
    from frame_range import select_frame_range
    from segmentation_output import segmentation_output_exists


def create_encoder(encoder_name):
    if encoder_name == "dinotxt":
        from dinotxt import DinoTxtWrapper

        return DinoTxtWrapper()
    if encoder_name == "dinov3":
        from dinov3 import DinoExtractor

        return DinoExtractor()
    if encoder_name == "clip":
        from CLIP import OpenCLIPNetwork, OpenCLIPNetworkConfig

        return OpenCLIPNetwork(OpenCLIPNetworkConfig)
    if encoder_name == "fastclip":
        from fastCLIP import OpenCLIPNetwork, OpenCLIPNetworkConfig

        return OpenCLIPNetwork(OpenCLIPNetworkConfig)
    if encoder_name == "siglip":
        from SigLIP import SigLIPNetwork

        return SigLIPNetwork()
    raise ValueError(f"Unsupported encoder: {encoder_name}")


def main():
    parser = argparse.ArgumentParser(
        description="Stream dataset preprocessing one image at a time."
    )
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument(
        "--start_frame",
        "--start-frame",
        type=int,
        default=0,
        help="First sorted frame index to process (inclusive, zero-based).",
    )
    parser.add_argument(
        "--end_frame",
        "--end-frame",
        type=int,
        default=None,
        help="Last sorted frame index to process (inclusive, zero-based; default: last frame).",
    )
    parser.add_argument(
        "--kf-every",
        "--kf_every",
        type=int,
        default=1,
        help="Process every Kth frame starting at start-frame (positive integer; default: 1).",
    )
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument(
        "--segmentation_method",
        choices=["sam", "fastsam"],
        default="sam",
    )
    parser.add_argument(
        "--sam_ckpt_path",
        type=str,
        default="ckpt/sam_vit_h_4b8939.pth",
    )
    parser.add_argument("--encoder", type=str, default="clip")
    parser.add_argument("--empty_bg", action="store_true", default=True)
    args = parser.parse_args()

    dataset_path = args.dataset_path
    if "scannet" in dataset_path.lower():
        image_folder = os.path.join(dataset_path, "color")
    else:
        image_folder = os.path.join(dataset_path, "images")

    all_image_names = sorted(os.listdir(image_folder))
    image_names = select_frame_range(
        all_image_names,
        args.start_frame,
        args.end_frame,
        args.kf_every,
    )
    save_folder = os.path.join(dataset_path, "preprocess")
    os.makedirs(save_folder, exist_ok=True)
    end_frame = args.end_frame if args.end_frame is not None else len(all_image_names) - 1
    print(
        f"Running streaming preprocessing: {dataset_path} | "
        f"frames {args.start_frame}-{end_frame} (inclusive, every {args.kf_every} frame(s), "
        f"{len(image_names)} of {len(all_image_names)})"
    )

    if args.segmentation_method == "sam":
        print(f"Image segmentation, method: SAM(langsplat), empty background: {args.empty_bg}")
    else:
        print(f"Image segmentation, method: FastSAM, empty background: {args.empty_bg}")
    segmentation_processor = None
    levels = ["l"]

    print(f"Extract features, method: {args.encoder}")
    model = create_encoder(args.encoder)
    feature_extractor = FeatureExtractor(save_folder, model)

    warned_large_image = False
    for file_name in tqdm(image_names, desc="Processing files"):
        image_name = file_name.split(".")[0]
        with torch.no_grad():
            if segmentation_output_exists(save_folder, file_name):
                print(f"Skipping existing segmentation: {file_name}")
            else:
                if segmentation_processor is None:
                    if args.segmentation_method == "sam":
                        from sam import SAMProcessor

                        segmentation_processor = SAMProcessor(
                            sam_ckpt_path=args.sam_ckpt_path,
                            device="cuda",
                        )
                    else:
                        from fastSAM import FastSAMProcessor

                        segmentation_processor = FastSAMProcessor(
                            model_path=args.sam_ckpt_path,
                            device="cuda" if torch.cuda.is_available() else "cpu",
                        )

                image_path = os.path.join(image_folder, file_name)
                image = cv2.imread(image_path)
                if image is None:
                    raise ValueError(f"Could not read image: {image_path}")

                original_height, original_width = image.shape[:2]
                if args.resolution == -1:
                    if original_height > 1080 and not warned_large_image:
                        print("[ INFO ] Large image detected (>1080P), rescaling to 1080P.")
                        warned_large_image = True
                    scale = original_height / 1080 if original_height > 1080 else 1
                else:
                    scale = original_width / args.resolution

                new_height = int(original_height / scale)
                new_width = int(original_width / scale)
                image = cv2.resize(image, (new_width, new_height))

                with open(os.path.join(save_folder, "resolution.txt"), "w") as resolution_file:
                    resolution_file.write(f"{new_width} {new_height}\n")

                segmentation_processor.process_images(
                    image,
                    image_name,
                    save_folder,
                    empty_bg=args.empty_bg,
                )

            for level in levels:
                feature_extractor.create_features(
                    image_name,
                    method=args.encoder,
                    level=level,
                )


if __name__ == "__main__":
    main()
