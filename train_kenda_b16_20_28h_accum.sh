#!/bin/bash
# JiT-B/16 next-day jump model (20-28h leads, config_kenda_20_28h.yml) with the accumulation channels: the 20-28h run
# (train_kenda_b16_20_28h.sh) continued from its epoch 40 with the changes of the day-model accumulation run
# (train_kenda_b16_accum.sh). The jump is where the accumulation matters most: the window I0 -> target spans the night,
# so overnight snowfall or melt can change the scene, and I0 (a day old) does not show it.
# - --accumulation: config_kenda_20_28h.yml's data.accumulation block: snowfall, rainfall and melt in each weather
#   window (log1p mm, normalised with data/weather/kenda/accum_stats_20_28h.npz) and the window coverage, after the DEM:
#   4 more channels per weather time step (14 -> 18). Windows: wt = (I0, target] (20-28 h, overnight), w0 =
#   (It_prev, I0] (It_prev is 48 h before the target), wt_prev = the 24 h before It_prev.
# - Frame dropout: I0 and It_prev 0.10 each (was 0.05), both together 0.15 (was 0.05); --fallback_ref_drop: when
#   It_prev is dropped, the It_prev fallback reference goes too.
# - I0 noise augmentation (--cond_noise_max 1.5, sigma ~ U(0, 1.5), sigma as a model input; Denoiser.noise_I0). Higher
#   than the day run's 0.5: at 0.5 I0's large scales stay closer to the clean I0 (25-30 dB at 64-128 px) than the real
#   I0 -> target change over 20-28 h (22-23 dB), so the model can still copy a day-old cloud/fog layout; above ~1.0
#   (a third of the samples) they are no more reliable than that change and the weather has to come from KENDA. For
#   the day model, sampling with a noisy I0 (0.4) gave sharper cloud edges; rollout_chain.py --cond_noise_jump sets it.
# - --init_from: the 20-28h run's epoch 40 (the checkpoint used in the chained rollouts), EMA1. The weather projection
#   is extended with zero weights for the accumulation channels and the noise-level embedding starts at zero, so the
#   model starts out exactly as epoch 40 (checked: same loss, bit-identical samples with a clean I0). Fresh optimizer
#   and schedule (1 warmup epoch). INIT=<checkpoint file> to start from another checkpoint.
# - Same settings as the 20-28h run otherwise: batch 16, blr 3e-4, --grad_ckpt, noise_scale 2.0, turn_tokens 192,
#   weather dropout 0.1 (CFG), reference dropout 0.2, lead input.
# - --resume: restarts this run from its own last checkpoint if the job is interrupted (then --init_from is ignored)
# Check that the model reads the accumulation: results/jit_kenda_b16_accum_x512/chain-eval-e19/cf_snow.py (day model)
# swaps the snowfall input on fixed frames and seeds; the same test applies to a jump checkpoint.

# Host memory (dataloader workers): two malloc arenas per process stop the fragmentation growth (see train_kenda_b32.sh)
export MALLOC_ARENA_MAX=2
INIT=${INIT:-./results/jit_kenda_b16_20_28h_x512/checkpoint-40.pth}

torchrun --nproc_per_node=1 --nnodes=1 --node_rank=0 \
main_jit.py \
--config config_kenda_20_28h.yml --accumulation \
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
--cond_noise_max 1.5 \
--lead_input \
--init_from "$INIT" --init_key model_ema1 \
--output_dir ./results/jit_kenda_b16_20_28h_accum_x512 --resume ./results/jit_kenda_b16_20_28h_accum_x512 \
--data_path ./data
