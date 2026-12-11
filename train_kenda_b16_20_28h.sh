#!/bin/bash
# JiT-B/16 on native field of view panoramas at height 512, KENDA weather + DEM: the next-day jump model trained on
# leads 20-28h (config_kenda_20_28h.yml) instead of exactly 24h (train_kenda_b16_24h.sh), for the chained rollouts
# (rollout_chain.py --jump_config config_kenda_20_28h.yml: the jump is made at +24h).
# - Data (config_kenda_20_28h.yml): I0 a real frame, target 20 to 28h later (hourly leads); It_prev 48h before the
#   target (the target's time of day, 20-28h before I0); daylight triples only (sun >= 5 deg); no stale I0.
#   About 7x the samples of the +24h-only config: less repetition, and a jump from any morning hour.
# - --lead_input tells the leads apart (It - I0 in hours, 20-28 here).
# - A new run with its own optimizer, schedule and epoch count, starting from the weights of the hourly DEM run
#   (--init_from, EMA1), like the +24h-only run (jit_kenda_b16_24h_x512), so the two can be compared.
#   INIT=<checkpoint file> to start from another checkpoint (default: the hourly DEM run's latest).
# - Same settings as the +24h-only run: batch 16, blr 3e-4, --grad_ckpt, noise_scale 2.0, turn_tokens 192.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_dem_x512/checkpoint-last.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config_kenda_20_28h.yml \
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
--init_from "$INIT" --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_20_28h_x512 --resume ./results/jit_kenda_b16_20_28h_x512 \
--data_path ./data
