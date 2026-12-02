#!/bin/bash
# JiT-B/32 on native field of view panoramas at height 512 (hourly x512 images), KENDA weather (config.yml:
# data.weather_zarr kenda.zarr, data.weather_variables, 13 weather channels per time step), conditioned on a
# clear-sky reference frame with the It_prev fallback (data.reference.fallback prev24h, age channel 1.0).
# - 512 x W/32 patches: up to 16 x 128 = 2048 image tokens, as many as the B/16 runs at height 256, but the pixel-space
#   tensors (noise, conditioning frames, loss) are 4x larger: about 1.4 GB per sample instead of 1.0 GB, so about
#   31 GB at batch 16 and 58 GB at batch 32 (from the 23.1 GB peak of the B/16 reference run at batch 16).
#   Add --grad_ckpt (about 30% slower, about 0.6 GB per sample) on GPUs with less memory.
# - --turn_tokens defaults to 96 at 32 px patches and height 512 (same angle per token as B/16 at 256)
# - --init_from: warm start from the B/16 reference model at height 256 (same token geometry and RoPE frequencies).
#   The transformer blocks are copied; the patch embedding (32 px), the output layer and the weather embedder
#   (13 instead of 18 channels) start fresh. Remove the two --init_* lines to train from scratch.
# - --noise_scale 2.0: higher resolutions need more noise to hide the coarse content at a given t (JiT uses 2.0 at 512)
# - --resume: restarts this run from its own last checkpoint if the job is interrupted

# Host memory (dataloader workers): glibc keeps one malloc arena per thread and never returns the memory fragmented by
# decoding images of many sizes, so the workers grew from 103 to 158 GB over the first epoch and the job was OOM-killed
# when the next epoch refilled the prefetch queues. Two arenas per process usually stop that growth (check host_mem_gb).
export MALLOC_ARENA_MAX=2

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/32 --fused_attn \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--online_eval --skip_fid --eval_freq 1 \
--num_images 16 --gen_bsz 8 --grid_size 4 --sample_ema 2 \
--noise_scale 2.0 \
--batch_size 32 --blr 1.5e-4 \
--epochs 100 --warmup_epochs 1 --steps_per_epoch 5000 --save_last_freq 1 \
--num_workers 40 --prefetch_factor 1 \
--weather_patch_size 4 --cond_drop_prob 0.05 --cond_drop_both_prob 0.05 --weather_drop_prob 0.1 \
--ref_drop_prob 0.2 \
--output_dir ./results/jit_kenda_b32_x512 --resume ./results/jit_kenda_b32_x512 \
--data_path ./data
