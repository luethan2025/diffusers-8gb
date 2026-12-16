#!/bin/sh

export MODEL_NAME="Tongyi-MAI/Z-Image"
export PROMPT_FILE="benchmark/dreambooth/prompts/test_lora_checkpoints_dreambooth.txt"
export CHECKPOINT_DIR="trained-sdxl-lora"
export SPECIAL_TOKEN="sks"
export CLASS_INSTANCE="dog"
export OUTPUT_DIR="trained-z-image-lora"
export BNB_QUANTIZATION_CONFIG_PATH="configs/bnb/dreambooth/train_dreambooth_lora_z_image.json"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python benchmark/dreambooth/test_lora_checkpoints_dreambooth_lora_z_image.py \
  --pretrained_model_name_or_path="$MODEL_NAME" \
  --mixed_precision="bf16" \
  --bnb_quantization_config_path="$BNB_QUANTIZATION_CONFIG_PATH" \
  --prompts_file="$PROMPT_FILE" \
  --special_token="$SPECIAL_TOKEN" \
  --class_instance="$CLASS_INSTANCE" \
  --checkpoint_dir="$CHECKPOINT_DIR" \
  --output_dir="$OUTPUT_DIR" \
  --resolution=768
