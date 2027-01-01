import argparse
import os

import torch
from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Estimate image normal maps.")
    parser.add_argument(
        "--estimator",
        type=str,
        choices=["normal_bae"],
        default="normal_bae",
        help="Normal estimator to use.",
    )
    parser.add_argument(
        "--inference_on_cpu",
        action="store_true",
        help="Force inference to use the CPU, even when CUDA is available.",
    )
    parser.add_argument(
        "--instance_data_dir",
        type=str,
        default=None,
        help="A folder containing the training data.",
    )
    parser.add_argument(
        "--instance_data",
        type=str,
        default=None,
        help="Training data file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="The output directory where normal maps will be written to.",
    )
    return parser.parse_args(input_args)


def main():
    args = parse_args()

    if args.instance_data_dir is not None:
        image_dir = args.instance_data_dir
        output_dir = os.path.join(image_dir, args.output_dir)
        image_files = sorted(
            filename
            for filename in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, filename))
            and os.path.splitext(filename)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not image_files:
            raise ValueError(
                f"No supported images found in {image_dir!r}. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_IMAGE_EXTENSIONS))}."
            )
    elif args.instance_data is not None:
        output_dir = os.path.join(os.path.dirname(args.instance_data), args.output_dir)
        image_files = [args.instance_data]
    else:
        raise ValueError("Either --instance_data_dir or --instance_data must be provided.")

    os.makedirs(output_dir, exist_ok=True)

    device = "cpu"
    if not args.inference_on_cpu and torch.cuda.is_available():
        device = "cuda:0"
    if args.estimator == "normal_bae":
        from controlnet_aux import NormalBaeDetector

        detector = NormalBaeDetector.from_pretrained("lllyasviel/Annotators").to(device)
    else:
        raise ValueError(f"Unsupported normal estimator: {args.estimator}")

    for image_file in image_files:
        if args.instance_data_dir is not None:
            image_path = os.path.join(args.instance_data_dir, image_file)
        else:
            image_path = args.instance_data
        with Image.open(image_path) as input_image:
            normal_map = detector(input_image.convert("RGB"), output_type="pil")

        image_name, image_extension = os.path.splitext(os.path.basename(image_file))
        output_path = os.path.join(output_dir, f"{image_name}_normal_map{image_extension}")
        normal_map.save(output_path)


if __name__ == "__main__":
    main()
