#!/bin/sh

input_option=--instance_data_dir
if [ -f "$1" ]; then
  input_option=--instance_data
fi

python preprocess/controlnet_aux/estimate_pose.py \
  --inference_on_cpu \
  "$input_option" \
  "$1"
