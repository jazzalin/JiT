"""
Normalisation stats of the accumulation channels for a training config: (mean, std) of log1p(mm) per variable
(snowfall, rainfall, precip, melt), over the windows the config's samples use (wt: (I0, It], w0: (It_prev, I0],
wt_prev: the 24h before It_prev; see Photocast2DDatasetZarr, accum) and the cells of their weather crops.

The windows depend on the lead times and prev_offset, so a day model and a +24h model get different stats: run it
once per config and set data.accumulation.stats. Training records the values in the checkpoint (train_args.accum),
so evaluation does not depend on this file afterwards. Pooled over the three windows: the weather embedder is shared
by the three time steps, so one scaling keeps the same meaning of "mm" in each.

Usage:
    python scripts/accum_stats.py --config config.yml --out data/weather/kenda/accum_stats_day.npz
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from accumulation import ACCUM_VARIABLES  # noqa: E402
from photocast_dataloader import (Photocast2DDatasetZarr, camera_csv_path, open_weather, open_accum,  # noqa: E402
                                  weather_variables_from_cfg, triple_kwargs_from_cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--num_cameras', default=50, type=int, help='training cameras, evenly spaced in data.train')
    p.add_argument('--num_samples', default=4000, type=int, help='random samples (triples) over those cameras')
    p.add_argument('--seed', default=0, type=int)
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg['data'].setdefault('accumulation', {})['enabled'] = True
    accum = open_accum(cfg)
    accum = dict(accum, variables=list(ACCUM_VARIABLES), stats=None)  # raw totals of every variable
    weather = open_weather(cfg)
    train = cfg['data']['train']
    cams = [train[i] for i in np.unique(np.linspace(0, len(train) - 1, min(args.num_cameras, len(train))).round().astype(int))]

    datasets = []
    for cam in cams:
        try:
            datasets.append(Photocast2DDatasetZarr(
                csv_file=camera_csv_path(cfg, cam), image_root_dir=cfg['data']['image_root_dir'], shared_weather_ds=weather,
                weather_scaler_file=cfg['data']['weather_scaler_file'], weather_variables=weather_variables_from_cfg(cfg),
                viewshed_radius=cfg['data']['viewshed_radius'], lead_times=cfg['data']['lead_times'],
                lead_time_interval=cfg['data'].get('lead_time_interval', 10), date_ranges=cfg['data'].get('date_ranges'),
                minutes=cfg['data'].get('minutes'), accum=accum, **triple_kwargs_from_cfg(cfg)))
        except (FileNotFoundError, IndexError) as e:
            print('  skipping {}: {}'.format(cam, e))
    sizes = np.array([len(d) for d in datasets])
    print('{} cameras, {} samples; drawing {}'.format(len(datasets), sizes.sum(), args.num_samples))

    rng = np.random.default_rng(args.seed)
    picks = rng.choice(sizes.sum(), min(args.num_samples, sizes.sum()), replace=False)
    starts = np.concatenate([[0], np.cumsum(sizes)])
    values = {v: [] for v in ACCUM_VARIABLES}
    per_slot = {s: {v: [] for v in ACCUM_VARIABLES} for s in ('wt_prev', 'w0', 'wt')}
    coverage = []
    for n, k in enumerate(sorted(picks)):
        c = int(np.searchsorted(starts, k, side='right') - 1)
        d = datasets[c]
        t_prev, t0, t = (pd.Timestamp(d.times[i]) for i in d.pairs[k - starts[c]])
        windows = [(t_prev - pd.Timedelta(1, 'D'), t_prev), (min(t_prev, t0), t0), (min(t0, t), t)]
        totals = {dt: d.accum_totals(dt) for dt in {x for w in windows for x in w}}
        for slot, (a, b) in zip(('wt_prev', 'w0', 'wt'), windows):
            hours = (b - a) / pd.Timedelta(1, 'h')
            if hours <= 0 or totals[b]['hours'] == totals[a]['hours']:
                continue  # no data in the window: the loader sets the variables to 0 (their mean)
            coverage.append((totals[b]['hours'] - totals[a]['hours']) / hours)
            for v in ACCUM_VARIABLES:
                x = np.log1p(np.clip(np.nan_to_num(totals[b][v] - totals[a][v]), 0, None)).ravel()
                values[v].append(x)
                per_slot[slot][v].append(x.mean())
        if (n + 1) % 1000 == 0:
            print('  {} / {} samples'.format(n + 1, len(picks)), flush=True)

    out = {}
    for v in ACCUM_VARIABLES:
        x = np.concatenate(values[v])
        out[v] = np.array([x.mean(), max(x.std(), 1e-3)], dtype=np.float64)
        print('{:9s} log1p(mm) mean {:.3f} std {:.3f} | window means: {} | {:.1f}% of cells > 1 mm'.format(
            v, *out[v], ', '.join('{} {:.3f}'.format(s, np.mean(per_slot[s][v])) for s in per_slot),
            100 * np.mean(x > np.log1p(1.0))))
    print('coverage: mean {:.3f}, min {:.3f}'.format(np.mean(coverage), np.min(coverage)))
    # no makedirs: a missing folder usually means the data mount dropped (a local copy would hide the remount)
    assert os.path.isdir(os.path.dirname(os.path.abspath(args.out))), 'no folder for {} (is the data mount up?)'.format(args.out)
    np.savez(args.out, **out, config=args.config, num_samples=len(picks))
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
