"""
Two-day chained rollouts: an hourly model rolls out day 1, a +24h model jumps over the night, and the hourly model
rolls out day 2 from the generated frame.

From a real frame at t0 (day 1, e.g. 08:00 UTC):
  1. day 1: the hourly ("day") model rolls out t0 + L, ..., t0 + K L, as rollout_cameras.py (I0 = the previous step's
     forecast, It_prev = the real frame 24h before each target, which is before t0).
  2. jump: the next-day model (config_kenda_24h.yml, or config_kenda_20_28h.yml at its +24h lead) forecasts t0 + 24h from the real frame at t0 (It_prev = the real frame
     at t0 - 24h).
  3. day 2: the day model rolls out t0 + 24h + L, ..., t0 + 24h + K L with I0 = the jump forecast for the first step.
     The real frames 24h before the day-2 targets are day-1 frames after t0, unknown at t0: It_prev is the day-1
     forecast at that time instead (the same seed's), with --day2_prev forecast (default); --day2_prev real uses the
     real frames (an upper bound, not a forecast).
Only real frames up to t0 are used: the clear-sky reference frames of every step are selected strictly before t0,
including the day-2 steps (reference fallback: the step's It_prev, so the day-1 forecast on day 2). The weather is the
KENDA analysis at every time (oracle weather, as in training; ICON forecasts in operation).

Baselines:
  - persistence: the real frame at t0, for every lead
  - yesterday (day 2): the real day-1 frame at the same time of day (t0 + k L)
  - oracle day 2 (unless --no_oracle): the day model rolled out from the REAL frame at t0 + 24h (same noise as the day-2
    rollout): the day-2 error that is not due to the jump

Outputs (under --output_dir):
  - <camera>/<t0>/I0_t0.png, truth_+<h>h.png, chain_+<h>h_seed<s>.png (day 1, the jump at +24h, day 2),
    oracle_+<h>h_seed<s>.png
  - grids/<camera>_<t0>.jpg; metrics.json (per rollout and lead) and summary.json (per lead means), printed too
Metrics: PSNR against the truth, detail (high-frequency energy relative to the truth) and brightness difference.

Example (2 h steps 08-18 UTC on both days, two val cameras):
    python rollout_chain.py --day_checkpoint results/jit_kenda_b16_dem_x512/checkpoint-last.pth \\
        --jump_checkpoint results/jit_kenda_b16_24h_x512 --cameras 4b103019187cad2c84880580c78cd6a9 \\
        --start_times 2025-05-02_08:00 --step_min 120 --day_steps 5 --output_dir results/chain-test
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import yaml

from denoiser import Denoiser
from photocast_dataloader import (Photocast2DDatasetZarr, get_photocast_transforms, camera_csv_path, reference_from_cfg,
                                  open_weather, open_dem, open_accum, weather_variables_from_cfg, triple_kwargs_from_cfg)
from rollout_cameras import load_chain, load_reference_index, psnr, detail, hwc
from sample_cameras import resolve_checkpoint, to_unit, annotated_grid, save_image


def get_args_parser():
    parser = argparse.ArgumentParser('JiT two-day chained rollouts', add_help=False)
    parser.add_argument('--day_checkpoint', required=True, help='Hourly model: checkpoint file or run folder')
    parser.add_argument('--day_config', default='config.yml', help='Data config of the hourly model')
    parser.add_argument('--jump_checkpoint', required=True, help='+24h model: checkpoint file or run folder')
    parser.add_argument('--jump_config', default='config_kenda_24h.yml', help="Data config of the next-day model (config_kenda_24h.yml, config_kenda_20_28h.yml: jump at +24h)")
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--cameras', nargs='+', required=True, help='Camera hashes')
    parser.add_argument('--start_times', nargs='*', default=None,
                        help='Day-1 start times t0 (YYYY-mm-dd_HH:MM UTC, the real I0); default: --num_samples random '
                             'ones per camera at --start_hour')
    parser.add_argument('--start_hour', default=8, type=int, help='Hour (UTC) of the random start times')
    parser.add_argument('--num_samples', default=4, type=int, help='Random start times per camera')
    parser.add_argument('--step_min', default=None, type=int,
                        help='Day-model step in minutes (default: the longest lead of --day_config)')
    parser.add_argument('--day_steps', default=5, type=int, help='Steps per day (5 x 2h: t0 + 2h ... t0 + 10h)')
    parser.add_argument('--num_seeds', default=2, type=int, help='Chains per start time')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--ema', default='1', choices=['1', '2', 'none'])
    parser.add_argument('--cfg_day', default=1.0, type=float, help='Weather CFG scale of the day model')
    parser.add_argument('--cfg_jump', default=1.0, type=float, help='Weather CFG scale of the +24h model')
    parser.add_argument('--cond_noise_day', default=None, type=float,
                        help='I0 noise level of the day model (models trained with --cond_noise_max; default: its '
                             'training --cond_noise_sample, 0 = clean I0); models trained with --cond_noise_prev '
                             'noise It_prev too')
    parser.add_argument('--cond_noise_jump', default=None, type=float, help='Likewise for the +24h model')
    parser.add_argument('--mean_start', default=0.0, type=float,
                        help='Mean start of every step (both models): sampling starts from the model\'s one-step mean '
                             'prediction noised to this time, so the seeds share the large-scale weather (0 = off, e.g. 0.1)')
    parser.add_argument('--day2_prev', default='forecast', choices=['forecast', 'real'],
                        help='It_prev of the day-2 steps: the day-1 forecast at that time (default, no real frame after '
                             't0) or the real day-1 frame (an upper bound)')
    parser.add_argument('--no_oracle', action='store_true', help='Skip the day-2 rollout from the real t0 + 24h frame')
    parser.add_argument('--no_quantize', action='store_true', help='Feed float forecasts back (default: 8-bit)')
    parser.add_argument('--sampling_method', default='heun', type=str)
    parser.add_argument('--num_sampling_steps', default=50, type=int)
    return parser


def load_model(path, args, device):
    path = resolve_checkpoint(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    train_args = ckpt['args']
    train_args.sampling_method = args.sampling_method
    train_args.num_sampling_steps = args.num_sampling_steps
    model = Denoiser(train_args).to(device).eval()
    model.load_state_dict(ckpt[{'1': 'model_ema1', '2': 'model_ema2', 'none': 'model'}[args.ema]])
    print('{}: epoch {}, lead input {}, DEM {}, accumulation {}, reference {}'.format(
        path, ckpt.get('epoch', -1), model.use_lead, getattr(train_args, 'use_dem', False),
        (getattr(train_args, 'accum', None) or {}).get('variables'), model.use_reference))
    return model, train_args, path


class Side:
    """One model with its data config: datasets per camera at its lead, its reference settings and DEM"""

    def __init__(self, name, model, train_args, cfg, lead_min, weather):
        self.name, self.model, self.cfg, self.lead_min = name, model, cfg, lead_min
        img_h, img_w = model.img_size
        assert model.net.cylindrical, 'native field of view (cylindrical) models only'
        cfg['data']['img_size'] = [img_h, img_w]
        self.native_size = (img_h, cfg['data'].get('width_multiple', 32))
        self.transform = get_photocast_transforms(cfg, crop='native')
        self.reference = reference_from_cfg(cfg) if model.use_reference else None
        assert not model.use_reference or self.reference is not None, \
            '{} model takes a reference frame: enable data.reference in its config'.format(name)
        self.dem = open_dem(cfg, required=True) if getattr(train_args, 'use_dem', False) else None
        self.accum = open_accum(cfg, required=True, recorded=train_args.accum) if getattr(train_args, 'accum', None) else None
        self.weather = weather
        self.fallback = (self.reference or {}).get('fallback', 'none')

    def dataset(self, camera):
        cfg = self.cfg
        return Photocast2DDatasetZarr(csv_file=camera_csv_path(cfg, camera), image_root_dir=cfg['data']['image_root_dir'],
                                      shared_weather_ds=self.weather, weather_scaler_file=cfg['data']['weather_scaler_file'],
                                      weather_variables=weather_variables_from_cfg(cfg),
                                      viewshed_radius=cfg['data']['viewshed_radius'], img_transform=self.transform,
                                      lead_times=[self.lead_min, self.lead_min], date_ranges=cfg['data'].get('date_ranges'),
                                      minutes=cfg['data'].get('minutes'), native_size=self.native_size,
                                      reference=self.reference, dem=self.dem, accum=self.accum,
                                      **triple_kwargs_from_cfg(cfg))


def by_i0(ds):
    return {pd.Timestamp(t): i for i, t in enumerate(ds.times[ds.pairs[:, 1]])}


@torch.no_grad()
def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    S = args.num_seeds
    day_cfg = yaml.safe_load(open(args.day_config))
    jump_cfg = yaml.safe_load(open(args.jump_config))
    day_model, day_args, day_path = load_model(args.day_checkpoint, args, device)
    jump_model, jump_args, jump_path = load_model(args.jump_checkpoint, args, device)
    assert tuple(day_model.img_size) == tuple(jump_model.img_size), 'the two models must have the same image size'
    day_model.cfg_scale, jump_model.cfg_scale = args.cfg_day, args.cfg_jump
    for model, level in ((day_model, args.cond_noise_day), (jump_model, args.cond_noise_jump)):
        if level is not None:
            assert level == 0 or model.cond_noise_max > 0, 'I0 noise for a model trained without it (--cond_noise_max)'
            model.cond_noise_sample = level
    assert 0.0 <= args.mean_start < 1.0, '--mean_start must be in [0, 1)'
    day_model.mean_start = jump_model.mean_start = args.mean_start
    noise_note = lambda m: (', {} noise {}'.format('I0 + It_prev' if m.cond_noise_prev else 'I0', m.cond_noise_sample)
                            if m.cond_noise_max > 0 else '') + \
        (', mean start t={}'.format(m.mean_start) if m.mean_start > 0 else '')

    L = int(args.step_min or day_cfg['data']['lead_times'][1])
    K = args.day_steps
    J = 1440  # the jump: t0 to the same time the next day
    j_lo, j_hi = (int(v) for v in jump_cfg['data']['lead_times'])
    assert j_lo <= J <= j_hi, 'the jump config must include the lead 1440 min (lead_times {}-{})'.format(j_lo, j_hi)
    assert jump_model.use_lead or j_lo == j_hi, 'a jump model trained on several leads needs the lead input'
    assert K * L < triple_kwargs_from_cfg(day_cfg)['prev_offset'], 'day-1 It_prev must stay before t0'
    assert day_model.use_lead or day_cfg['data']['lead_times'][0] == day_cfg['data']['lead_times'][1] == L, \
        'the day model has no lead input: --step_min must be its training lead'
    weather = open_weather(day_cfg)
    day = Side('day', day_model, day_args, day_cfg, L, weather)
    jump = Side('jump', jump_model, jump_args, jump_cfg, J, open_weather(jump_cfg) if jump_cfg['data'].get(
        'weather_zarr') != day_cfg['data'].get('weather_zarr') else weather)
    leads1 = [(k + 1) * L / 60 for k in range(K)]
    leads2 = [24 + h for h in leads1]
    names = ['+{:g}h'.format(h) for h in leads1] + ['+24h'] + ['+{:g}h'.format(h) for h in leads2]
    print('Day model {} (step {} min, CFG {}{}), jump model {} (CFG {}{})'.format(
        day_path, L, args.cfg_day, noise_note(day_model), jump_path, args.cfg_jump, noise_note(jump_model)))
    print('Leads:', ', '.join(names), '| day-2 It_prev:', args.day2_prev)

    def gen(side, smp, I0, k, It_prev=None):
        """S forecasts of one step: I0 [S, 3, H, W]; It_prev [S, 3, H, W] replaces the sample's (and its reference
        when that is the It_prev fallback)"""
        model = side.model
        I0s, It, Ip, w0, wt, wtp, am, vm = [t.unsqueeze(0).to(device) for t in smp['tensors']]
        rep = lambda t: t.repeat_interleave(S, 0)
        Ip = rep(Ip) if It_prev is None else It_prev
        rest = [rep(t) for t in (w0, wt, wtp, am, vm)]
        if model.use_reference:
            Iref, age = rep(smp['reference'][0][None].to(device)), rep(smp['reference'][1][None].to(device))
            if It_prev is not None and smp.get('reference_fallback'):
                Iref = It_prev
            rest += [Iref, age]
        torch.manual_seed(args.seed * 1000 + k)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            x = model.generate(I0, Ip, *rest, lead=rep(smp['lead'][None].to(device)))
        x = x.float().clamp(-1, 1)
        if not args.no_quantize:
            x = torch.round((x + 1) * 127.5) / 127.5 - 1
        return x

    metrics = []
    for camera in args.cameras:
        try:
            ds_day, ds_jump = day.dataset(camera), jump.dataset(camera)
        except (FileNotFoundError, IndexError) as e:
            print('  skipping {}: {}'.format(camera, e))
            continue
        di, ji = by_i0(ds_day), by_i0(ds_jump)
        step = pd.Timedelta(L, 'min')
        # complete chains: day-1 steps from t0, the jump at t0, day-2 steps from t0 + 24h
        ok = [t for t in ji if all(t + k * step in di for k in range(K))
              and all(t + pd.Timedelta(1, 'D') + k * step in di for k in range(K))]
        if args.start_times:
            wanted = [pd.Timestamp(t.replace('_', ' ')) for t in args.start_times]
            starts = [t for t in wanted if t in ok]
            for t in wanted:
                if t not in ok:
                    print('  WARNING {}: no complete chain from {}'.format(camera[:8], t))
        else:
            cand = sorted(t for t in ok if t.hour == args.start_hour)
            rng = np.random.default_rng(args.seed)
            starts = [cand[j] for j in sorted(rng.choice(len(cand), min(args.num_samples, len(cand)), replace=False))] if cand else []
        print('  {}: {} chains{}'.format(camera, len(starts), ' from ' + ', '.join(t.strftime('%Y-%m-%d_%H:%M') for t in starts) if starts else ''))
        ref_day = load_reference_index(day.reference, camera) if day.reference else None
        ref_jump = load_reference_index(jump.reference, camera) if jump.reference else None

        for t0 in starts:
            cut = t0.to_datetime64()
            c1 = [di[t0 + k * step] for k in range(K)]
            c2 = [di[t0 + pd.Timedelta(1, 'D') + k * step] for k in range(K)]
            s1 = load_chain(ds_day, c1, args.seed, ref_day, day.reference, L, day.reference is not None, day.fallback)
            s2 = load_chain(ds_day, c2, args.seed, ref_day, day.reference, L, day.reference is not None, day.fallback, cutoff=cut)
            sj = load_chain(ds_jump, [ji[t0]], args.seed, ref_jump, jump.reference, J, jump.reference is not None, jump.fallback)[0]
            I0_real = s1[0]['tensors'][0]
            t0_name = t0.strftime('%Y-%m-%d_%H:%M')
            out = os.path.join(args.output_dir, camera, t0_name)
            save_image(to_unit(I0_real), os.path.join(out, 'I0_t0.png'))

            # day 1
            x, day1 = I0_real[None].to(device).repeat_interleave(S, 0), []
            for k, smp in enumerate(s1):
                x = gen(day, smp, x, k)
                day1.append(x)
            # jump, then day 2 from the jump forecast (It_prev: the same seed's day-1 forecast, or the real frame)
            xj = gen(jump, sj, I0_real[None].to(device).repeat_interleave(S, 0), 100)
            x, day2, oracle = xj, [], []
            for k, smp in enumerate(s2):
                x = gen(day, smp, x, 200 + k, It_prev=day1[k] if args.day2_prev == 'forecast' else None)
                day2.append(x)
            if not args.no_oracle:
                x = s2[0]['tensors'][0][None].to(device).repeat_interleave(S, 0)
                for k, smp in enumerate(s2):
                    x = gen(day, smp, x, 200 + k, It_prev=day1[k] if args.day2_prev == 'forecast' else None)
                    oracle.append(x)

            truths = [s['tensors'][1] for s in s1] + [sj['tensors'][1]] + [s['tensors'][1] for s in s2]
            fcs = day1 + [xj] + day2
            pers = hwc(I0_real)
            m = dict(camera=camera, t0=t0_name, targets=[s['datetimes'][2] for s in s1] + [sj['datetimes'][2]]
                     + [s['datetimes'][2] for s in s2], leads=[])
            rows = [('I0 (real)\n{}'.format(t0_name), [to_unit(I0_real)])]
            for n, (name, T, F) in enumerate(zip(names, truths, fcs)):
                tr = hwc(T)
                f = [hwc(F[s]) for s in range(S)]
                r = dict(lead=name, persistence_psnr=psnr(pers, tr), psnr_seeds=[psnr(y, tr) for y in f],
                         detail=float(np.mean([detail(y) for y in f])) / max(detail(tr), 1e-6),
                         brightness=float(np.mean([y.mean() - tr.mean() for y in f])))
                r['psnr'] = float(np.mean(r['psnr_seeds']))
                if n > K:  # day 2
                    k = n - K - 1
                    r['yesterday_psnr'] = psnr(hwc(truths[k]), tr)
                    if oracle:
                        r['oracle_psnr'] = float(np.mean([psnr(hwc(oracle[k][s]), tr) for s in range(S)]))
                m['leads'].append(r)
                save_image(to_unit(T), os.path.join(out, 'truth_{}.png'.format(name)))
                for s in range(S):
                    save_image(to_unit(F[s]), os.path.join(out, 'chain_{}_seed{}.png'.format(name, args.seed + s)))
                    if n > K and oracle:
                        save_image(to_unit(oracle[n - K - 1][s]), os.path.join(out, 'oracle_{}_seed{}.png'.format(name, args.seed + s)))
                kind = 'day 1' if n < K else 'jump' if n == K else 'day 2'
                rows.append(('truth {}\n{}'.format(name, m['targets'][n]), [to_unit(T)]))
                rows.append(('{} {}\nseed {}  {:.2f} dB'.format(kind, name, args.seed, r['psnr_seeds'][0]), [to_unit(F[0])]))
                if n > K and oracle:
                    rows.append(('oracle {}\n(real +24h start)'.format(name), [to_unit(oracle[n - K - 1][0])]))
            metrics.append(m)
            grid = annotated_grid([(l, [t.cpu() for t in ts]) for l, ts in rows],
                                  title='{} chained rollout from {}: day model CFG {}, jump CFG {}'.format(camera, t0_name, args.cfg_day, args.cfg_jump))
            os.makedirs(os.path.join(args.output_dir, 'grids'), exist_ok=True)
            grid.save(os.path.join(args.output_dir, 'grids', '{}_{}.jpg'.format(camera[:8], t0_name)), quality=90)
            print('    {}: '.format(t0_name) + ' | '.join('{} {:.2f}'.format(r['lead'], r['psnr']) for r in m['leads']), flush=True)
            torch.cuda.empty_cache()

    assert metrics, 'nothing rolled out'
    summary = []
    for n, name in enumerate(names):
        rs = [m['leads'][n] for m in metrics]
        row = dict(lead=name, samples=len(rs))
        for key in ('psnr', 'persistence_psnr', 'yesterday_psnr', 'oracle_psnr', 'detail', 'brightness'):
            if all(key in r for r in rs):
                row[key] = float(np.mean([r[key] for r in rs]))
        summary.append(row)
    os.makedirs(args.output_dir, exist_ok=True)
    json.dump(metrics, open(os.path.join(args.output_dir, 'metrics.json'), 'w'), indent=1)
    json.dump(dict(day_checkpoint=day_path, jump_checkpoint=jump_path, step_min=L, day_steps=K, cfg_day=args.cfg_day,
                   cfg_jump=args.cfg_jump, cond_noise_day=day_model.cond_noise_sample, cond_noise_jump=jump_model.cond_noise_sample, mean_start=args.mean_start, ema=args.ema, day2_prev=args.day2_prev, seeds=S, leads=summary),
              open(os.path.join(args.output_dir, 'summary.json'), 'w'), indent=1)
    print('== {} chained rollouts, PSNR (dB) per lead'.format(len(metrics)))
    print('   {:>6} | {:>7} {:>7} {:>9} {:>7} | {:>6}'.format('lead', 'chain', 'persist', 'yesterday', 'oracle', 'detail'))
    for r in summary:
        f = lambda key: '{:.2f}'.format(r[key]) if key in r else '-'
        print('   {:>6} | {:>7} {:>7} {:>9} {:>7} | {:>6}'.format(r['lead'], f('psnr'), f('persistence_psnr'),
                                                                 f('yesterday_psnr'), f('oracle_psnr'), f('detail')))


if __name__ == '__main__':
    main(get_args_parser().parse_args())
