#!/bin/bash
# JiT-B/16 day model (+1h / +2h steps), scene-anchored, with I0 and It_prev noised and dropped together: the day
# accumulation run (train_kenda_b16_accum.sh) continued from its last checkpoint (epoch 20) with the conditioning
# training of the jump model's anchor run (train_kenda_b16_20_28h_anchor.sh). Meant as the final day model of the
# two-day rollouts (rollout_chain.py).
# Why: in the two-day chains with the oldref e15 jump (results/jit_kenda_b16_20_28h_oldref_x512/chain-e15/) the day
# model sets the day-2 weather: from the jump frame it pulls every seed back to a generic sunny-morning / cloudy-
# afternoon cycle (fa9ea434 2024-06-19: clears the seed whose jump got the overcast right), and removes or keeps the
# snow regardless of the weather (b14fe0e1, 452f0c16). On day 2 its It_prev is the day-1 forecast and its reference a
# clear frame from before t0, so two of its three frames show day-1 weather; the jump model learnt to rely less on
# them with these changes.
# - --cond_noise_prev, --cond_noise_max 1.0: I0 and It_prev get noise of one shared level sigma ~ U(0, 1.0) (own draws;
#   the level is a model input, already trained to 0.5 in the accumulation run). Sampling at noise 0 (at most 0.4).
# - Frame dropout moved towards dropping both together: both 0.20 (was 0.15), each alone 0.05 (was 0.10).
# - --anchor_noise_max 0.5: a sample without a clear reference never loses I0 and It_prev together (I0 is kept), and its
#   frame noise stays in [0, 0.5], so no sample asks the model to invent the landscape.
# - config_day_anchor.yml: the reference is the latest clear frame 30 h to 29 days before I0 at the target's time of day
#   (was up to 14 d, no minimum), without the It_prev fallback: before, the reference was It_prev's own frame or its
#   neighbour in 15% of the samples and It_prev itself (fallback) in 37%, a clean copy of the noised It_prev. 75% of
#   the samples now have a reference (63% before), mean age 8.3 d.
# - Unchanged: accumulation channels (config.yml windows and stats), batch 16, blr 3e-4, noise_scale 2.0, turn_tokens
#   192, weather dropout 0.1 (CFG), reference dropout 0.2, lead input (+1h / +2h). No accumulation oversampling: >= 5 mm
#   of snowfall or melt within a 1-2 h step is too rare to matter. --fallback_ref_drop dropped (no fallback).
# - --init_from: the day accumulation run's last checkpoint, EMA1; same architecture, every tensor copied. Fresh
#   optimizer and schedule (1 warmup epoch). INIT=<checkpoint file> to start from another checkpoint.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)
# Evaluate with rollout_chain.py --day_config config_day_anchor.yml, so that the chain picks references as in training.

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_accum_x512/checkpoint-last.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config_day_anchor.yml --accumulation \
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
--weather_patch_size 4 --cond_drop_prob 0.05 --cond_drop_both_prob 0.2 --weather_drop_prob 0.1 \
--ref_drop_prob 0.2 \
--cond_noise_max 1.0 --cond_noise_prev --anchor_noise_max 0.5 \
--lead_input \
--init_from "$INIT" --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_day_anchor_x512 --resume ./results/jit_kenda_b16_day_anchor_x512 \
--data_path ./data
