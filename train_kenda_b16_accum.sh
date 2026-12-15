#!/bin/bash
# JiT-B/16 on native field of view panoramas at height 512, KENDA weather + DEM + accumulation channels: the hourly DEM
# run (train_kenda_b16_dem.sh, config.yml, +1h/+2h leads) with three changes, to make the model rely on the weather
# rather than copy its input frames (rollouts drifted with the frames, e.g. snow painted at dusk with 0 mm snowfall):
# - --accumulation: config.yml's data.accumulation block (accumulation.py, Magnusson et al. 2014): snowfall, rainfall
#   and melt in each weather window (log1p mm, normalised with data/weather/kenda/accum_stats_day.npz) and the window
#   coverage, after the DEM: 4 more channels per weather time step (14 -> 18). Store: data/weather/kenda/accum.zarr
#   (scripts/accum_to_zarr.py), stats from scripts/accum_stats.py.
# - Frame dropout: I0 and It_prev 0.10 each (was 0.05), both together 0.15 (was 0.05): ~16% of the samples are
#   forecast from the weather, the DEM and the clear-sky reference only. --fallback_ref_drop: when It_prev is dropped,
#   the It_prev fallback reference (samples without a clear frame) goes too, so those samples see no real frame.
# - I0 noise augmentation (--cond_noise_max 0.5): I0 + sigma * noise, sigma ~ U(0, 0.5) per sample (images in [-1, 1]),
#   half white and half smooth at the patch scale (Denoiser.noise_I0), with sigma as a model input. In rollouts I0 is
#   a forecast: the model learns not to trust it blindly. Sampling uses a clean I0 by default; rollout_chain.py
#   --cond_noise_day / rollout_cameras.py --cond_noise set a level (> 0: more weight on the weather).
# - --init_from: the DEM run's latest weights (epoch 28, EMA1). The weather embedding's input projection is extended
#   with zero weights for the 4 accumulation channels and the noise-level embedding starts at zero, so the model starts
#   out exactly as the DEM run (with a clean I0) and learns the new inputs from there; init_weights lists what it does
#   not copy (only the extended weather projection and the new cond_noise_embedder should appear).
#   INIT=<checkpoint file> to start from another checkpoint.
# - Same settings as the DEM run otherwise: batch 16, blr 3e-4, --grad_ckpt, noise_scale 2.0, turn_tokens 192,
#   weather dropout 0.1 (CFG), reference dropout 0.2, lead input.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_dem_x512/checkpoint-last.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config.yml --accumulation \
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
--weather_patch_size 4 --cond_drop_prob 0.1 --cond_drop_both_prob 0.15 --weather_drop_prob 0.1 \
--ref_drop_prob 0.2 --fallback_ref_drop \
--cond_noise_max 0.5 \
--lead_input \
--init_from "$INIT" --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_accum_x512 --resume ./results/jit_kenda_b16_accum_x512 \
--data_path ./data
