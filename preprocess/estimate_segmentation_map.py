import argparse
import os

from PIL import Image


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def _use_cpu_nms_for_sam():
    from torchvision.ops import batched_nms
    import controlnet_aux.segment_anything.automatic_mask_generator as automatic_mask_generator

    # This GPU's TorchVision build does not provide a compatible CUDA NMS kernel.
    def cpu_batched_nms(boxes, scores, idxs, iou_threshold):
        keep = batched_nms(
            boxes.cpu(),
            scores.cpu(),
            idxs.cpu(),
            iou_threshold=iou_threshold,
        )
        return keep.to(device=boxes.device)

    automatic_mask_generator.batched_nms = cpu_batched_nms


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Estimate image segmentation maps.")
    parser.add_argument(
        "--estimator",
        type=str,
        choices=["sam"],
        default="sam",
        help="Segmentation estimator to use.",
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
        help="The output directory where segmentation maps will be written to.",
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

    if args.estimator == "sam":
        if args.inference_on_cpu:
            # SamDetector selects CUDA internally when a GPU is visible.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""

        from controlnet_aux import SamDetector

        detector = SamDetector.from_pretrained(
            "ybelkada/segment-anything",
            subfolder="checkpoints",
        )
        if not args.inference_on_cpu:
            _use_cpu_nms_for_sam()
    else:
        raise ValueError(f"Unsupported segmentation estimator: {args.estimator}")

    for image_file in image_files:
        if args.instance_data_dir is not None:
            image_path = os.path.join(args.instance_data_dir, image_file)
        else:
            image_path = args.instance_data
        with Image.open(image_path) as input_image:
            segmentation_map = detector(input_image.convert("RGB"), output_type="pil")

        image_name, image_extension = os.path.splitext(os.path.basename(image_file))
        output_path = os.path.join(output_dir, f"{image_name}_segmentation_map{image_extension}")
        segmentation_map.save(output_path)


if __name__ == "__main__":
    main()
