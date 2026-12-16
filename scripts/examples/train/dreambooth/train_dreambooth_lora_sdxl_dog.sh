#!/bin/sh

export MODEL_NAME="stabilityai/stable-diffusion-xl-base-1.0"
export INSTANCE_DIR="datasets/dreambooth/dog"
export OUTPUT_DIR="trained-sdxl-lora"
export BNB_QUANTIZATION_CONFIG_PATH="configs/bnb/dreambooth/train_dreambooth_lora_sdxl.json"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

accelerate launch examples/dreambooth/train_dreambooth_lora_sdxl.py \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --instance_data_dir=$INSTANCE_DIR \
  --output_dir=$OUTPUT_DIR \
  --mixed_precision="bf16" \
  --variant="fp16" \
  --bnb_quantization_config_path="$BNB_QUANTIZATION_CONFIG_PATH" \
  --gradient_checkpointing \
  --cache_latents \
  --offload \
  --instance_prompt="a photo of sks dog" \
  --resolution=768 \
  --train_batch_size=1 \
  --use_8bit_adam \
  --gradient_accumulation_steps=4 \
  --optimizer="adamW" \
  --learning_rate=1e-4 \
  --rank=32 \
  --lora_alpha=16 \
  --lora_layers="to_k,to_q,to_v,to_out.0" \
  --checkpointing_steps=1000 \
  --report_to="tensorboard" \
  --lr_scheduler="constant" \
  --lr_warmup_steps=100 \
  --max_train_steps=1000 \
  --resume_from_checkpoint="latest" \
  --seed="0"