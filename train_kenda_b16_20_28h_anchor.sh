#!/bin/bash
# JiT-B/16 next-day jump model (20-28h leads), scene-anchored: the oldref jump run (train_kenda_b16_20_28h_oldref.sh)
# continued from its last checkpoint with the changes below. Priority: a scene without artefacts over slightly better
# weather. The oldref e13 transition tests (results/jit_kenda_b16_20_28h_accum_x512/eval-e16/, *_o13.jpg) kept the
# weather gains at sampling noise 0, but the scene broke where the model had no anchor: on f27ffa25 2024-09-05 (no
# clear reference) it reshaped the rocks and invented a pylon at noise 1.0. In oldref training about 24% of the
# samples showed no usable scene: 10% with both frames dropped and no reference, ~14% with both frames noised above
# 1.0 and no reference.
# - --anchor_noise_max 0.5: a sample without a clear reference (none, or dropped by --ref_drop_prob) never loses I0 and
#   It_prev together (I0 is kept), and its frame noise level is drawn in [0, 0.5] instead of [0, 1.0], where the
#   landscape stays readable. Samples with a reference are unchanged: I0 and It_prev can both be hidden, the reference
#   then anchors the scene (tested on the clouding cases: reference only keeps the landscape).
# - --cond_noise_max 1.0 (was 1.5): sampling uses noise 0 (at most 0.4); levels above 1.0 mostly trained scene
#   invention. The noise-level input is unchanged, so the checkpoint loads as is.
# - config_kenda_20_28h_anchor.yml: references up to 29 days old (was 14), 75% of the samples have one (was 61%).
# - Unchanged: accumulation channels with the snowfall / snowmelt oversampling (melt kept: the melt-swap test on the
#   oldref e13, eval-e16/cf_melt_o13.jpg, showed the bare snow patches on b51475c6 do not follow the melt input),
#   It_prev noised with I0 (--cond_noise_prev), frame dropout 0.05 each / 0.2 both, reference at least 30 h before I0,
#   batch 16, blr 3e-4, noise_scale 2.0, weather dropout 0.1, reference dropout 0.2, lead input.
# - --init_from: the oldref run's last checkpoint, EMA1; same architecture, every tensor copied. Fresh optimizer and
#   schedule (1 warmup epoch). INIT=<checkpoint file> to start from another checkpoint.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)
# Evaluate with --jump_config config_kenda_20_28h_anchor.yml, so that rollouts pick the references as in training.

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_20_28h_oldref_x512/checkpoint-last.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config_kenda_20_28h_anchor.yml --accumulation \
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
--output_dir ./results/jit_kenda_b16_20_28h_anchor_x512 --resume ./results/jit_kenda_b16_20_28h_anchor_x512 \
--data_path ./data
