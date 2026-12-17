#!/bin/bash
# JiT-B/16 next-day jump model (20-28h leads) with I0 and It_prev noised and dropped together, and older references:
# the accumulation jump run (train_kenda_b16_20_28h_accum.sh) continued from its epoch 16 with the changes below.
# Why: the e16 persistence tests (results/jit_kenda_b16_20_28h_accum_x512/eval-e16/) showed that every recent clear
# frame carries today's sky into the forecast: hiding I0 alone (noise or black) left It_prev and the reference (~1 h
# before I0 in the clouding cases) to keep the seeds sunny under 85-100% KENDA cloud.
# - --cond_noise_prev: It_prev gets noise of the same level as I0 (sigma ~ U(0, 1.5), own noise draw; the level input
#   is shared, so the checkpoint loads unchanged). High levels hide both recent frames together. Sampling:
#   rollout_chain.py --cond_noise_jump / rollout_cameras.py --cond_noise noise both.
# - Frame dropout moved towards dropping both together: both 0.20 (was 0.15), each alone 0.05 (was 0.10). I0 is still
#   present in 76% of the samples (77% before), but a missing frame is now mostly missing with the other one.
# - config_kenda_20_28h_oldref.yml: the reference is the latest clear frame at least 30 h before I0 (min_age_days 1.25;
#   mean age 5.5 d instead of 4.3 d; 61% of the samples have one, 64% before) and there is no It_prev fallback (it
#   would be a clean copy of the noised It_prev), so the reference shows the scene but not the current sky. 30 h, not
#   24 h: It_prev is 20-28 h before I0 at the target's time of day, and a 24 h minimum still picks It_prev's own frame
#   or its neighbour in 8% of the samples (0% at 30 h). --fallback_ref_drop is moot without the fallback.
# - Oversampling of the snowfall / snowmelt samples (data.accum_oversample in the config): the samples with >= 5 mm of
#   snowfall or of realised snowmelt between I0 and the target (camera crop; scripts/accum_camera_series.py, run once:
#   data/weather/kenda/accum_camera_series.npz) are drawn 3x as often: 8.4% of the samples, 22% of the draws. The
#   accumulation input weights barely moved in the accumulation run (0.002 per weight vs 0.075 for the other channels
#   after 16 epochs): too few samples where the overnight snowfall or melt changes the scene, not too low a LR.
# - --init_from: the accumulation jump run's last checkpoint (epoch 16), EMA1; same architecture, so every tensor is
#   copied. Fresh optimizer and schedule (1 warmup epoch). INIT=<checkpoint file> to start from another checkpoint.
# - Same settings otherwise: accumulation channels, batch 16, blr 3e-4, noise_scale 2.0, turn_tokens 192, weather
#   dropout 0.1 (CFG), reference dropout 0.2, lead input.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)
# Evaluate with --jump_config config_kenda_20_28h_oldref.yml, so that rollouts pick the references as in training.

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_20_28h_accum_x512/checkpoint-last.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config_kenda_20_28h_oldref.yml --accumulation \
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
--cond_noise_max 1.5 --cond_noise_prev \
--lead_input \
--init_from "$INIT" --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_20_28h_oldref_x512 --resume ./results/jit_kenda_b16_20_28h_oldref_x512 \
--data_path ./data
