#!/bin/bash
# JiT-B/16 on native field of view panoramas at height 512, KENDA weather + DEM, clear-sky reference frame with the
# It_prev fallback: the B/16 x512 fine-tune (results/jit_kenda_b16_x512) with the elevation added as a weather channel.
# - DEM: config.yml data.dem (zarr from scripts/dem_to_zarr.py). Its crop around the camera, on the same 1 km cells as
#   the weather crop, is the 14th channel of each of the 3 weather time steps (13 KENDA channels before).
# - --init_from: starts from the B/16 x512 epoch-25 EMA1 weights. Every tensor is copied, except the weather
#   embedding's input projection, which gets one more input channel: copied for the 13 weather channels, zero for the
#   DEM. The model therefore starts out exactly as B/16 e25 and learns to use the elevation from there.
# - Persistence / lag (config.yml): +1h and +2h targets (data.lead_times, +2h drawn twice as often) with the lead time
#   as a model input (--lead_input, zero-initialised like the DEM, so the start is still exactly B/16 e25), and the
#   stale-I0 augmentation (data.stale_i0: 15% of the samples get an I0 1-2h older than the weather says).
#   Roll out with 2h steps (rollout_cameras.py --step_min 120, the default with this config).
# - --weather_patch_size must match the source run (4, as in train_kenda_b32.sh), or the weather embedding starts fresh
#   (init_weights prints every tensor it does not copy: check that only nothing or the DEM extension is listed).
# - Same settings as the B/16 run: batch 16, blr 3e-4 (lr 1.875e-5), --grad_ckpt, noise_scale 2.0, turn_tokens 192
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--model JiT-B/16 --fused_attn --grad_ckpt \
--turn_tokens 192 \
--proj_dropout 0.0 \
--P_mean -0.8 --P_std 0.8 \
--online_eval --skip_fid --eval_freq 1 \
--num_images 16 --gen_bsz 8 --grid_size 4 --sample_ema 2 \
--noise_scale 2.0 \
--batch_size 16 --blr 3e-4 \
--epochs 50 --warmup_epochs 1 --steps_per_epoch 5000 --save_last_freq 1 \
--num_workers 40 --prefetch_factor 1 \
--weather_patch_size 4 --cond_drop_prob 0.05 --cond_drop_both_prob 0.05 --weather_drop_prob 0.1 \
--ref_drop_prob 0.2 \
--lead_input \
--init_from ./results/jit_kenda_b16_x512 --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_dem_x512 --resume ./results/jit_kenda_b16_dem_x512 \
--data_path ./data
