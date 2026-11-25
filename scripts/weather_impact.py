"""
Impact of the weather input on the forecasts, in two stages:

  generate (needs the model, run in the training env):
    For each sample (one 2 h forecast: I0, It_prev, the weather analyses w0 / wt / wt_prev, the reference):
      - CFG sweep: the forecast at every --cfg weather guidance scale with the same noise. CFG 0 is the
        null-weather forecast (the model's prediction when the weather input is dropped), CFG 1 the plain
        conditional forecast, CFG > 1 extrapolates away from the null-weather forecast.
      - Weather swap: the forecast at --swap_cfg with the target weather wt replaced by the clearest and the
        cloudiest INCA analysis of the same camera at the same time of day within --swap_days (w0, wt_prev, the
        images and the time-of-day channels stay real). This isolates what the target weather changes.
    Saves per sample (<output_dir>/<camera>/<I0 time>/): I0.png, truth.png, cfg<c>_seed<s>.png,
    swap_<real|clear|cloudy>_seed<s>.png and weather.npz (raw INCA fields of w0 / wt / donors, the grid
    coordinates around the camera, the camera geometry).

  plot (numpy / PIL / matplotlib only, any env):
    - Sky mask per camera from its clearest frames; north-offset calibration from the sun position in clear
      frames (the `north` metadata can be off by tens of degrees).
    - Per sample: the INCA cloud cover (CT) and sunshine (SU) maps around the camera next to the panoramas
      (truth and forecasts), aligned by azimuth, with the cloud-cover profile (mean CT per azimuth sector between
      --ray_km) against the image cloudiness per sector (1 - blue fraction of the sky pixels).
    - Metrics per CFG: PSNR, sky cloud-fraction error, and the azimuthal correlations r(CT, image cloudiness)
      for the truth and the forecasts, r(forecast, truth cloudiness).
    - Weather-swap figure and summary plots, metrics.json.

Examples:
    python weather_impact.py generate --checkpoint results/jit_native_p16_ref \\
        --cameras 527f953c3776c0552355d4a154c2b4e8 91e60d49c99ebd99bc13590ba2a500ec --num_samples 3
    python weather_impact.py plot results/jit_native_p16_ref/weather-checkpoint-last
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

WEATHER_COLUMNS = ['FF', 'PT', 'WG', 'CT', 'RS', 'Z0', 'TW', 'TD', 'TG', 'ZS', 'RR', 'SU', 'ZM', 'DD', 'TT']
CT, SU, RR = WEATHER_COLUMNS.index('CT'), WEATHER_COLUMNS.index('SU'), WEATHER_COLUMNS.index('RR')


def sun_azel(t, lat, lon):
    """Sun azimuth (degrees clockwise from North) and elevation (degrees) at UTC time t (NOAA approximation)"""
    t = pd.Timestamp(t)
    h = t.hour + t.minute / 60
    g = 2 * np.pi / 365 * (t.dayofyear - 1 + (h - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    ha = np.radians((h * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    zen = np.arccos(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha))
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(decl) * np.cos(la))) + 180
    return float(az % 360), float(90 - np.degrees(zen))


# ================================================================================================ generate

def generate_args(parser):
    parser.add_argument('--checkpoint', default='results/jit_native_p16_ref', type=str,
                        help='Checkpoint file, or a run folder (uses checkpoint-last.pth)')
    parser.add_argument('--config', default='config.yml', type=str)
    parser.add_argument('--output_dir', default=None, type=str, help='Default: <run>/weather-<checkpoint name>')
    parser.add_argument('--cameras', nargs='*', default=None, help='Camera hashes (default: --num_cameras of --split)')
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--num_cameras', default=3, type=int)
    parser.add_argument('--num_samples', default=3, type=int,
                        help='Samples per camera, chosen automatically among daytime forecasts as those whose target '
                             'cloud cover varies most with azimuth (partly cloudy: a cloud position to get right)')
    parser.add_argument('--start_times', nargs='*', default=None,
                        help='Explicit I0 times (YYYY-mm-dd_HH:MM) instead of the automatic choice')
    parser.add_argument('--candidates', default=300, type=int, help='Random daytime samples scored per camera')
    parser.add_argument('--min_sun_elev', default=12.0, type=float)
    parser.add_argument('--cfg', nargs='+', default=[0.0, 1.0, 2.0, 3.0, 4.0], type=float,
                        help='Weather CFG scales (0 = null weather)')
    parser.add_argument('--swap_cfg', default=2.0, type=float, help='CFG scale of the weather-swap forecasts')
    parser.add_argument('--swap_days', default=20, type=int, help='Donor weather within this many days of the target')
    parser.add_argument('--no_swap', action='store_true')
    parser.add_argument('--num_seeds', default=2, type=int)
    parser.add_argument('--ema', default='1', choices=['1', '2', 'none'])
    parser.add_argument('--no_reference', action='store_true', help='Reference models: replace the reference by the missing one')
    parser.add_argument('--crop', default='center', choices=['center', 'random'])
    parser.add_argument('--sampling_method', default='heun', type=str)
    parser.add_argument('--num_sampling_steps', default=50, type=int)
    parser.add_argument('--seed', default=0, type=int)
    return parser


def ct_profile_score(ct, x_km, y_km, rmin, rmax, sector=30):
    """Std of the sector means of a cloud-cover field (row 0 = North): high when the cloud cover depends on azimuth"""
    X, Y = np.meshgrid(x_km, y_km)
    d, b = np.hypot(X, Y), np.degrees(np.arctan2(X, Y)) % 360
    ring = (d >= rmin) & (d <= rmax) & np.isfinite(ct)
    means = [np.nanmean(ct[ring & (b >= a) & (b < a + sector)]) for a in range(0, 360, sector)
             if (ring & (b >= a) & (b < a + sector)).any()]
    return float(np.std(means)) if means else 0.0, float(np.nanmean(ct[ring])) if ring.any() else np.nan


def run_generate(args):
    import torch
    import xarray as xr
    import yaml
    from denoiser import Denoiser
    from photocast_dataloader import (Photocast2DDatasetZarr, get_photocast_transforms, camera_csv_path,
                                      reference_from_cfg, normalize_weather, open_weather,
                                      weather_variables_from_cfg)
    from sample_cameras import resolve_checkpoint, to_unit, load_sample, save_image

    device = torch.device('cuda')
    ckpt_path = resolve_checkpoint(args.checkpoint)
    ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    output_dir = args.output_dir or os.path.join(os.path.dirname(ckpt_path), 'weather-{}'.format(ckpt_name))
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    train_args = checkpoint['args']
    train_args.sampling_method = args.sampling_method
    train_args.num_sampling_steps = args.num_sampling_steps
    model = Denoiser(train_args).to(device).eval()
    model.load_state_dict(checkpoint[{'1': 'model_ema1', '2': 'model_ema2', 'none': 'model'}[args.ema]])
    epoch = checkpoint.get('epoch', -1)
    print('Checkpoint: {} (epoch {}), EMA {}'.format(ckpt_path, epoch, args.ema))
    img_h, img_w = model.img_size
    cylindrical = model.net.cylindrical
    cfg['data']['img_size'] = [img_h, img_w]
    native_size = (img_h, cfg['data'].get('width_multiple', 32)) if cylindrical else None
    transform = get_photocast_transforms(cfg, crop='native' if cylindrical else args.crop)
    reference = reference_from_cfg(cfg) if model.use_reference else None
    radius_km = cfg['data']['viewshed_radius'] / 1000

    weather = open_weather(cfg)
    cameras = args.cameras
    if not cameras:
        split = cfg['data'][args.split]
        idx = np.unique(np.linspace(0, len(split) - 1, min(args.num_cameras, len(split))).round().astype(int))
        cameras = [split[i] for i in idx]
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'settings.json'), 'w') as f:
        json.dump(dict(checkpoint=ckpt_path, epoch=epoch, ema=args.ema, cfg=args.cfg, swap_cfg=args.swap_cfg,
                       swap_days=args.swap_days, num_seeds=args.num_seeds, reference=reference is not None and not args.no_reference,
                       viewshed_radius_km=radius_km, cameras=cameras), f, indent=1)

    S = args.num_seeds
    for camera in cameras:
        try:
            ds = Photocast2DDatasetZarr(csv_file=camera_csv_path(cfg, camera), image_root_dir=cfg['data']['image_root_dir'],
                                        shared_weather_ds=weather, weather_scaler_file=cfg['data']['weather_scaler_file'],
                                        weather_variables=weather_variables_from_cfg(cfg),
                                        viewshed_radius=cfg['data']['viewshed_radius'], img_transform=transform,
                                        lead_times=cfg['data']['lead_times'], date_ranges=cfg['data'].get('date_ranges'), minutes=cfg['data'].get('minutes'),
                                        native_size=native_size, reference=reference)
        except (FileNotFoundError, IndexError) as e:
            print('  skipping {}: {}'.format(camera, e))
            continue
        lat, lon = float(ds.data['latitude'].iloc[0]), float(ds.data['longitude'].iloc[0])
        bx0, by0, bx1, by1 = ds.bbox
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        crop = ds._weather_ds.sel(x=slice(bx0, bx1), y=slice(by0, by1))
        x_km = (crop.x.values - cx) / 1000
        y_km = (crop.y.values[::-1] - cy) / 1000  # row 0 = North, as in get_weather_crop
        ct_all = crop['CT']
        i0_times = pd.DatetimeIndex(ds.times[ds.pairs[:, 1]])
        tg_times = pd.DatetimeIndex(ds.times[ds.pairs[:, 2]])

        if args.start_times:
            wanted = {pd.Timestamp(t.replace('_', ' ')) for t in args.start_times}
            picks = [i for i, t in enumerate(i0_times) if t in wanted]
        else:
            day = np.array([min(sun_azel(a, lat, lon)[1], sun_azel(b, lat, lon)[1]) >= args.min_sun_elev
                            for a, b in zip(i0_times, tg_times)])
            cand = np.flatnonzero(day)
            rng = np.random.default_rng(args.seed)
            cand = rng.choice(cand, size=min(args.candidates, len(cand)), replace=False)
            scored = []
            for i in cand:
                ct = ct_all.sel(datetime=tg_times[i]).values[::-1]
                score, mean = ct_profile_score(ct, x_km, y_km, 1.0, radius_km)
                if 15 <= mean <= 85:
                    scored.append((score, i))
            picks, days = [], set()
            for score, i in sorted(scored, reverse=True):
                if tg_times[i].date() not in days:
                    picks.append(i)
                    days.add(tg_times[i].date())
                if len(picks) == args.num_samples:
                    break
        print('  {}: {} samples: {}'.format(camera[:8], len(picks), ', '.join(f'{i0_times[i]:%Y-%m-%d %H:%M}' for i in picks)), flush=True)

        for idx in picks:
            smp = load_sample(ds, idx, args.seed)
            dprev, d0, dt = smp['datetimes']
            t_target = tg_times[idx]
            sample_dir = os.path.join(output_dir, camera, d0)
            os.makedirs(sample_dir, exist_ok=True)
            I0, It, It_prev, w0, wt, wt_prev, am, vm = [t.unsqueeze(0).to(device) for t in smp['tensors']]
            rep = lambda t: t.repeat_interleave(S, 0)
            Iref = age = None
            if model.use_reference:
                Iref, age = smp['reference'][0][None].to(device), smp['reference'][1][None].to(device)
                if args.no_reference:
                    Iref, age = torch.full_like(Iref, -1.0), torch.full_like(age, -1.0)

            def forecast(wt_in, cfg_scale):
                model.cfg_scale = cfg_scale
                torch.manual_seed(args.seed * 100003 + idx)  # the same noise for every CFG and weather
                extra = [rep(Iref), rep(age)] if Iref is not None else []
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    x = model.generate(rep(I0), rep(It_prev), rep(w0), rep(wt_in), rep(wt_prev), rep(am), rep(vm), *extra)
                return x.float().clamp(-1, 1)

            save_image(to_unit(I0[0]).cpu(), os.path.join(sample_dir, 'I0.png'))
            save_image(to_unit(It[0]).cpu(), os.path.join(sample_dir, 'truth.png'))
            save_image(to_unit(It_prev[0]).cpu(), os.path.join(sample_dir, 'It_prev.png'))
            if Iref is not None and smp.get('reference_time'):
                save_image(to_unit(smp['reference'][0]).cpu(), os.path.join(sample_dir, 'reference.png'))
            for c in args.cfg:
                x = forecast(wt, c)
                for s in range(S):
                    save_image(to_unit(x[s]).cpu(), os.path.join(sample_dir, 'cfg{:g}_seed{}.png'.format(c, s)))

            raw = {'w0': ds.get_weather_crop(pd.Timestamp(i0_times[idx])).numpy(),
                   'wt': ds.get_weather_crop(pd.Timestamp(t_target)).numpy()}
            donors = {}
            if not args.no_swap:
                # same time of day, +-swap_days around the target; clearest and cloudiest mean cloud cover in the viewshed
                cands = [t_target + pd.Timedelta(days=k) for k in range(-args.swap_days, args.swap_days + 1) if k != 0]
                cands = [t for t in cands if t in ct_all.indexes['datetime']]
                means = [(ct_profile_score(ct_all.sel(datetime=t).values[::-1], x_km, y_km, 0.0, radius_km)[1], t) for t in cands]
                means = [(m, t) for m, t in means if np.isfinite(m)]
                real_mean = ct_profile_score(raw['wt'][CT], x_km, y_km, 0.0, radius_km)[1]
                if means:
                    for name, (m, t) in (('clear', min(means, key=lambda v: v[0])), ('cloudy', max(means, key=lambda v: v[0]))):
                        if abs(m - real_mean) < 20:
                            continue  # not different enough from the real weather to tell anything
                        w = ds.get_weather_crop(pd.Timestamp(t))
                        w[-2:] = torch.from_numpy(raw['wt'][-2:])  # keep the target's day of year and time of day
                        raw[f'donor_{name}'] = w.numpy()
                        donors[name] = f'{t:%Y-%m-%d_%H:%M}'
                        x = forecast(normalize_weather(w, ds.std_scaler)[None].to(device), args.swap_cfg)
                        for s in range(S):
                            save_image(to_unit(x[s]).cpu(), os.path.join(sample_dir, 'swap_{}_seed{}.png'.format(name, s)))
                x = forecast(wt, args.swap_cfg)
                for s in range(S):
                    save_image(to_unit(x[s]).cpu(), os.path.join(sample_dir, 'swap_real_seed{}.png'.format(s)))

            np.savez_compressed(os.path.join(sample_dir, 'weather.npz'), x_km=x_km, y_km=y_km, **raw)
            meta = dict(camera=camera, split='val' if camera in cfg['data']['val'] else 'train', datetimes=[dprev, d0, dt],
                        reference_time=smp.get('reference_time', '') if Iref is not None and not args.no_reference else '',
                        lat=lat, lon=lon, north=float(ds.north), angle=float(ds.angle), donors=donors,
                        cfg=args.cfg, swap_cfg=args.swap_cfg, num_seeds=S, columns=WEATHER_COLUMNS + ['doy', 'tod'],
                        reference_dir=reference['dir'] if reference else None,
                        image_root_dir=cfg['data']['image_root_dir'])
            with open(os.path.join(sample_dir, 'sample.json'), 'w') as f:
                json.dump(meta, f, indent=1)
            print('    {} {}: done{}'.format(camera[:8], d0, (', swaps: ' + ', '.join(f'{k} {v}' for k, v in donors.items())) if donors else ''), flush=True)


# ================================================================================================ plot

def load_rgb(path, size=None):
    from PIL import Image
    im = Image.open(path).convert('RGB')
    if size is not None and im.size != size:
        im = im.resize(size, Image.BICUBIC)
    return np.asarray(im, np.float32) / 255


def blue_mask(x):
    """Blue-sky pixels (the criterion of the clearing analyses)"""
    return ((x[..., 2] - x[..., 0]) > 0.08) & (x[..., 2] > 0.35)


def camera_calibration(meta, size, n=12):
    """
    Sky mask (pixels blue in most of the camera's clearest frames) and the north offset (degrees to add to the
    metadata azimuth), from the sun position in clear frames: (sky [H, W] bool, offset or None, offsets list)
    """
    path = os.path.join(meta['reference_dir'] or 'data/images/references', meta['camera'] + '.csv')
    if not os.path.exists(path):
        return None, None, []
    idx = pd.read_csv(path, parse_dates=['time'])
    idx = idx[idx['valid'] & (idx['sun_elev'] > 15)].sort_values('clear_score', ascending=False).head(n)
    root = meta.get('image_root_dir', 'data/images')
    masks, offsets = [], []
    for _, r in idx.iterrows():
        p = os.path.join(root, r['path']) if not os.path.isabs(r['path']) else r['path']
        if not os.path.exists(p):
            p = os.path.join('data', r['path'])
        if not os.path.exists(p):
            continue
        x = load_rgb(p)
        masks.append(blue_mask(load_rgb(p, size)))
        # sun: the column with the most saturated pixels in the upper half
        W = x.shape[1]
        sat = (x[: x.shape[0] // 2].mean(-1) > 0.98).sum(0).astype(np.float32)
        if sat.max() < 5:
            continue
        col = int(np.argmax(np.convolve(sat, np.ones(15), 'same')))
        az, el = sun_azel(r['time'], meta['lat'], meta['lon'])
        if el < 8:
            continue
        pred = (az / meta['angle'] + meta['north']) * W  # column of the sun by the metadata
        if meta['angle'] < 360 and not (0 <= pred % (W * 360 / meta['angle']) < W):
            continue
        offsets.append(float(((col - pred) / W * meta['angle'] + 180) % 360 - 180))
    sky = (np.mean(masks, 0) >= 0.5) if masks else None
    off = None
    if len(offsets) >= 3:
        # robust: the median of the frames within 15 degrees of the overall median (glare and reflections give outliers)
        med = np.median(offsets)
        inl = [o for o in offsets if abs(o - med) <= 15]
        if len(inl) >= max(3, 0.6 * len(offsets)):
            off = float(np.median(inl))
    return sky, off, offsets


def column_azimuth(W, meta, offset):
    """Azimuth (degrees clockwise from North) of every image column"""
    return ((np.arange(W) + 0.5) / W - meta['north']) * meta['angle'] + (offset or 0.0)


def sector_profiles(x, sky, az, ct, x_km, y_km, rmin, rmax, sector):
    """Per azimuth sector: image cloudiness (1 - blue fraction of the sky pixels) and mean INCA cloud cover"""
    X, Y = np.meshgrid(x_km, y_km)
    d, b = np.hypot(X, Y), np.degrees(np.arctan2(X, Y)) % 360
    ring = (d >= rmin) & (d <= rmax)
    blue = blue_mask(x)
    az = az % 360
    centers, cloud, cct = [], [], []
    for a in np.arange(0, 360, sector):
        cols = (az >= a) & (az < a + sector)
        m = sky[:, cols] if sky is not None else None
        cells = ring & (b >= a) & (b < a + sector) & np.isfinite(ct)
        if cols.sum() == 0 or m is None or m.sum() < 50 or cells.sum() == 0:
            continue
        centers.append(a + sector / 2)
        cloud.append(1 - blue[:, cols][m].mean())
        cct.append(np.nanmean(ct[cells]) / 100)
    return np.array(centers), np.array(cloud), np.array(cct)


def corr(a, b):
    if len(a) < 4 or np.std(a) < 1e-3 or np.std(b) < 1e-3:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def psnr(a, b):
    return float(-10 * np.log10(((a - b) ** 2).mean() + 1e-12))


def run_plot(args):
    import warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    from matplotlib.colors import LinearSegmentedColormap

    root = args.dir
    fig_dir = os.path.join(root, 'figures')
    os.makedirs(fig_dir, exist_ok=True)
    samples = sorted(os.path.dirname(os.path.join(dp, f)) for dp, _, fs in os.walk(root) for f in fs if f == 'sample.json')
    assert samples, 'no samples under ' + root
    INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
    SEQ = ['#9ec5ef', '#5b9be0', '#2a78d6', '#1b4f9a', '#0f2e5c']  # CFG 0 .. 4 (light to dark)
    calib, results = {}, []

    for sd in samples:
        meta = json.load(open(os.path.join(sd, 'sample.json')))
        wz = np.load(os.path.join(sd, 'weather.npz'))
        x_km, y_km = wz['x_km'], wz['y_km']
        truth = load_rgb(os.path.join(sd, 'truth.png'))
        H, W = truth.shape[:2]
        cam = meta['camera']
        if cam not in calib:
            sky, off, offs = camera_calibration(meta, (W, H))
            calib[cam] = (sky, off, offs)
            print('{}: north offset {} (from {} clear frames: {})'.format(
                cam[:8], 'n/a' if off is None else f'{off:+.0f} deg', len(offs), ' '.join(f'{o:+.0f}' for o in offs)))
        sky, off, _ = calib[cam]
        if sky is None or sky.shape != (H, W):
            sky = np.zeros((H, W), bool); sky[: int(0.35 * H)] = True
        az = column_azimuth(W, meta, off)
        ct_t = wz['wt'][CT]
        prof = lambda x, ct=ct_t: sector_profiles(x, sky, az, ct, x_km, y_km, args.ray_km[0], args.ray_km[1], args.sector)
        cen, cloud_truth, ct_prof = prof(truth)
        S = meta['num_seeds']
        res = dict(camera=cam, split=meta['split'], I0=meta['datetimes'][1], target=meta['datetimes'][2],
                   reference=meta['reference_time'], north_offset=off,
                   ct_mean=float(np.nanmean(ct_t)), ct_sector_std=float(np.std(ct_prof)) if len(ct_prof) else np.nan,
                   truth_cloud=float(1 - blue_mask(truth)[sky].mean()),
                   r_ct_truth=corr(ct_prof, cloud_truth), persistence=psnr(load_rgb(os.path.join(sd, 'I0.png')), truth),
                   cfg={}, swap={})
        fc = {}
        for c in meta['cfg']:
            xs = [load_rgb(os.path.join(sd, 'cfg{:g}_seed{}.png'.format(c, s))) for s in range(S)]
            fc[c] = xs
            pr = [prof(x)[1] for x in xs]
            res['cfg'][f'{c:g}'] = dict(
                psnr=float(np.mean([psnr(x, truth) for x in xs])),
                cloud=float(np.mean([1 - blue_mask(x)[sky].mean() for x in xs])),
                r_ct=float(np.nanmean([corr(ct_prof, p) for p in pr])),
                r_truth=float(np.nanmean([corr(cloud_truth, p) for p in pr])))
        for name in ('real', 'clear', 'cloudy'):
            f0 = os.path.join(sd, f'swap_{name}_seed0.png')
            if not os.path.exists(f0):
                continue
            xs = [load_rgb(os.path.join(sd, f'swap_{name}_seed{s}.png')) for s in range(S)]
            ctw = wz['wt' if name == 'real' else f'donor_{name}'][CT]
            res['swap'][name] = dict(donor=meta['donors'].get(name, meta['datetimes'][2]), ct_mean=float(np.nanmean(ctw)),
                                     cloud=float(np.mean([1 - blue_mask(x)[sky].mean() for x in xs])),
                                     psnr=float(np.mean([psnr(x, truth) for x in xs])),
                                     r_ct=float(np.nanmean([corr(prof(x, ctw)[2], prof(x, ctw)[1]) for x in xs])))
        results.append(res)

        # ---------------------------------------------------------------- per-sample figure: maps + aligned panoramas
        order = np.argsort(az % 360)  # columns sorted by azimuth: x axis = azimuth
        az_sorted = (az % 360)[order]
        show = [('Truth', truth)] + [(f'CFG {c:g}' + (' (null weather)' if c == 0 else ''), fc[c][0]) for c in meta['cfg']]
        n = len(show)
        from matplotlib.colors import LinearSegmentedColormap
        cloud_cmap = LinearSegmentedColormap.from_list('cloud', ['#2a78d6', '#9cc3ee', '#f2f2f0'])  # blue sky -> white cloud
        fig = plt.figure(figsize=(19, 1.5 + 1.45 * n + 2.6), dpi=110)
        fig.patch.set_facecolor(SURF)
        gs = fig.add_gridspec(n + 2, 2, width_ratios=[1.25, 3.4], height_ratios=[1] * n + [1.6, 0.25], wspace=0.12, hspace=0.45)
        ext = [x_km[0] - 0.5, x_km[-1] + 0.5, y_km[-1] - 0.5, y_km[0] + 0.5]
        for k, (lab, field, cmap, vmax) in enumerate((('INCA cloud cover CT at the target time (%)', ct_t, cloud_cmap, 100),
                                                      ('Sunshine SU at the target time (%)', wz['wt'][SU], 'YlOrBr', 100))):
            ax = fig.add_subplot(gs[0:n, 0] if k == 0 else gs[n:n + 2, 0])
            im = ax.imshow(field, extent=ext, origin='upper', cmap=cmap, vmin=0, vmax=vmax)
            ax.plot(0, 0, marker='*', color='#d83a2c', ms=14, mec='white')
            for a in np.arange(0, 360, 45):
                ax.plot([0, args.ray_km[1] * np.sin(np.radians(a))], [0, args.ray_km[1] * np.cos(np.radians(a))], color='#d83a2c', lw=0.5, alpha=0.6)
                ax.text(1.08 * args.ray_km[1] * np.sin(np.radians(a)), 1.08 * args.ray_km[1] * np.cos(np.radians(a)), f'{a:.0f}°',
                        ha='center', va='center', fontsize=7, color='#d83a2c')
            if meta['angle'] < 360:
                a0, a1 = az.min(), az.max()
                ax.add_patch(Wedge((0, 0), args.ray_km[1], 90 - a1, 90 - a0, fill=False, ec='#d83a2c', lw=1.2))
            for r in args.ray_km:
                ax.add_patch(plt.Circle((0, 0), r, fill=False, ec='#d83a2c', lw=0.6, ls='--'))
            ax.set_title(lab, fontsize=9, loc='left', color=INK)
            ax.set_xlabel('km East', fontsize=8, color=INK2); ax.set_ylabel('km North', fontsize=8, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).ax.tick_params(labelsize=7)
        for k, (lab, x) in enumerate(show):
            ax = fig.add_subplot(gs[k, 1])
            ax.imshow(x[:, order], extent=[az_sorted[0], az_sorted[-1], H, 0], aspect='auto')
            extra = '' if k == 0 else '  {:.1f} dB, r(CT) {:+.2f}'.format(psnr(x, truth), corr(ct_prof, prof(x)[1]))
            if k == 0:
                extra = '  r(CT) {:+.2f}'.format(res['r_ct_truth'])
            ax.set_title(lab + '   ' + extra.strip(), fontsize=8.5, loc='left', color=INK, pad=3)
            ax.set_yticks([]); ax.set_xticks(np.arange(0, 361, 45)); ax.set_xlim(0, 360)
            ax.tick_params(labelsize=7, colors=INK2, labelbottom=False)
        ax = fig.add_subplot(gs[n, 1])
        ax.set_facecolor(SURF)
        if len(cen):
            ax.bar(cen, ct_prof, width=args.sector * 0.9, color='#c9c8c3', label='INCA cloud cover CT (sector mean)')
            ax.plot(cen, cloud_truth, color=INK, lw=2, marker='o', ms=3, label='Truth: image cloudiness')
            for j, c in enumerate(meta['cfg']):
                ax.plot(cen, np.mean([prof(x)[1] for x in fc[c]], 0), color=SEQ[min(j, len(SEQ) - 1)], lw=1.4,
                        label=f'Forecast CFG {c:g} (2 seeds)')
        ax.set_xlim(0, 360); ax.set_ylim(0, 1.05); ax.set_xticks(np.arange(0, 361, 45))
        ax.set_xlabel('Azimuth (degrees from North{})'.format('' if off is None else f', north corrected by {off:+.0f}°'), fontsize=8, color=INK2)
        ax.set_ylabel('Cloud fraction', fontsize=8, color=INK2)
        ax.tick_params(labelsize=7, colors=INK2); ax.grid(True, axis='y', color=GRID)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=7, frameon=False, ncol=4, loc='upper left', bbox_to_anchor=(0, -0.28))
        fig.suptitle('{} ({} camera) I0 {} → target {} UTC{}: forecasts by weather CFG (same noise), seed 0'.format(
            cam[:8], 'unseen' if meta['split'] == 'val' else 'training', meta['datetimes'][1].replace('_', ' '),
            meta['datetimes'][2].replace('_', ' '), ', reference ' + meta['reference_time'].replace('_', ' ') if meta['reference_time'] else ''),
            x=0.01, ha='left', fontsize=11, color=INK)
        fig.savefig(os.path.join(fig_dir, 'weather_{}_{}.jpg'.format(cam[:8], meta['datetimes'][1].replace(':', '-'))),
                    facecolor=SURF, bbox_inches='tight', pil_kwargs=dict(quality=88))
        plt.close(fig)

        # ---------------------------------------------------------------- weather-swap figure
        if res['swap']:
            names = [nm for nm in ('clear', 'real', 'cloudy') if nm in res['swap']]
            fig, axes = plt.subplots(S + 2, len(names), figsize=(6.2 * len(names), 1.6 * (S + 2) + 2.2), dpi=110,
                                     gridspec_kw=dict(height_ratios=[2.2] + [1] * (S + 1)))
            fig.patch.set_facecolor(SURF)
            axes = np.atleast_2d(axes).reshape(S + 2, len(names))
            for j, nm in enumerate(names):
                field = wz['wt' if nm == 'real' else f'donor_{nm}'][CT]
                ax = axes[0, j]
                ax.imshow(field, extent=ext, origin='upper', cmap=LinearSegmentedColormap.from_list('cloud', ['#2a78d6', '#9cc3ee', '#f2f2f0']), vmin=0, vmax=100)
                ax.plot(0, 0, marker='*', color='#d83a2c', ms=12, mec='white')
                ax.set_title('{} weather: CT {:.0f}%\n({})'.format(
                    {'real': 'Real target', 'clear': 'Clearest', 'cloudy': 'Cloudiest'}[nm], res['swap'][nm]['ct_mean'],
                    res['swap'][nm]['donor'].replace('_', ' ')), fontsize=9, color=INK)
                ax.set_xticks([]); ax.set_yticks([])
                axes[1, j].imshow(truth); axes[1, j].set_ylabel('Truth' if j == 0 else '', fontsize=8)
                for s in range(S):
                    x = load_rgb(os.path.join(sd, f'swap_{nm}_seed{s}.png'))
                    axes[2 + s, j].imshow(x)
                    axes[2 + s, j].set_title('seed {}: sky cloud fraction {:.2f}'.format(s, 1 - blue_mask(x)[sky].mean()), fontsize=8, color=INK2)
                for a in axes[1:, j]:
                    a.set_xticks([]); a.set_yticks([])
            fig.suptitle('{} I0 {} → {} UTC: the same forecast (CFG {:g}, same noise) with the target weather swapped'.format(
                cam[:8], meta['datetimes'][1].replace('_', ' '), meta['datetimes'][2].replace('_', ' '), meta['swap_cfg']),
                x=0.01, ha='left', fontsize=11, color=INK)
            fig.tight_layout()
            fig.savefig(os.path.join(fig_dir, 'swap_{}_{}.jpg'.format(cam[:8], meta['datetimes'][1].replace(':', '-'))),
                        facecolor=SURF, pil_kwargs=dict(quality=88))
            plt.close(fig)
        print('{} {}: CT {:.0f}% (sector std {:.2f}), truth cloud {:.2f}, r(CT, truth) {:+.2f} | '.format(
            cam[:8], res['I0'], res['ct_mean'], res['ct_sector_std'], res['truth_cloud'], res['r_ct_truth'])
            + ' | '.join('cfg {}: {:.2f} dB cloud {:.2f} r(CT) {:+.2f} r(truth) {:+.2f}'.format(c, v['psnr'], v['cloud'], v['r_ct'], v['r_truth'])
                         for c, v in res['cfg'].items())
            + ('' if not res['swap'] else ' | swap cloud: ' + ', '.join(f"{k} {v['cloud']:.2f}" for k, v in res['swap'].items())))

    with open(os.path.join(root, 'metrics.json'), 'w') as f:
        json.dump(results, f, indent=1)

    # -------------------------------------------------------------------- summary
    cfgs = sorted({float(c) for r in results for c in r['cfg']})
    key = lambda c: f'{c:g}'
    tab = lambda m, sub=None: np.array([[r['cfg'][key(c)][m] for c in cfgs] for r in results if sub is None or r['split'] == sub])
    print('\n== {} samples ({} unseen-camera)'.format(len(results), sum(r['split'] == 'val' for r in results)))
    print('   CFG | PSNR (all / unseen / train) | |cloud - truth| | r(CT, forecast) | r(forecast, truth)')
    err = np.abs(tab('cloud') - np.array([r['truth_cloud'] for r in results])[:, None])
    for j, c in enumerate(cfgs):
        u, t = tab('psnr', 'val'), tab('psnr', 'train')
        print('  {:4g} | {:6.2f} / {} / {} | {:.3f} | {:+.2f} | {:+.2f}'.format(
            c, tab('psnr')[:, j].mean(), f'{u[:, j].mean():6.2f}' if len(u) else '   -  ', f'{t[:, j].mean():6.2f}' if len(t) else '   -  ',
            err[:, j].mean(), np.nanmean(tab('r_ct')[:, j]), np.nanmean(tab('r_truth')[:, j])))
    print('  truth: r(CT, truth cloudiness) {:+.2f}, persistence PSNR {:.2f}'.format(
        np.nanmean([r['r_ct_truth'] for r in results]), np.mean([r['persistence'] for r in results])))
    sw = [r for r in results if 'clear' in r['swap'] or 'cloudy' in r['swap']]
    if sw:
        for nm in ('clear', 'real', 'cloudy'):
            v = [r['swap'][nm]['cloud'] for r in sw if nm in r['swap']]
            ct = [r['swap'][nm]['ct_mean'] for r in sw if nm in r['swap']]
            print('  swap {:6s}: {} samples, INCA CT {:.0f}%, forecast sky cloud fraction {:.2f}'.format(nm, len(v), np.mean(ct), np.mean(v)))

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), dpi=130)
    fig.patch.set_facecolor(SURF)
    panels = [('PSNR against the truth (dB)', tab('psnr'), np.mean([r['persistence'] for r in results]), 'persistence'),
              ('|forecast − truth| sky cloud fraction', err, None, None),
              ('r(INCA cloud cover, forecast cloudiness)\nacross azimuth sectors', tab('r_ct'), np.nanmean([r['r_ct_truth'] for r in results]), 'truth'),
              ('r(forecast, truth cloudiness)\nacross azimuth sectors', tab('r_truth'), None, None)]
    for ax, (title, m, ref, rlab) in zip(axes, panels):
        ax.set_facecolor(SURF)
        for row in m:
            ax.plot(cfgs, row, color='#c9c8c3', lw=0.8, alpha=0.8)
        ax.plot(cfgs, np.nanmean(m, 0), color='#2a78d6', lw=2.4, marker='o', label='mean of samples')
        if ref is not None:
            ax.axhline(ref, color=INK2, ls=(0, (4, 3)), lw=1)
            ax.text(cfgs[-1], ref, rlab + ' ', ha='right', va='bottom', fontsize=8, color=INK2)
        ax.set_title(title, fontsize=9.5, loc='left', color=INK)
        ax.set_xlabel('Weather CFG scale (0 = null weather)', fontsize=8, color=INK2)
        ax.set_xticks(cfgs); ax.tick_params(labelsize=8, colors=INK2); ax.grid(True, axis='y', color=GRID)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'summary_cfg.png'), facecolor=SURF)
    plt.close(fig)

    if sw:
        fig, ax = plt.subplots(figsize=(6.5, 4), dpi=130)
        fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
        cols = {'clear': '#e8a33a', 'real': '#2a78d6', 'cloudy': '#52514e'}
        for r in sw:
            pts = [(r['swap'][nm]['ct_mean'], r['swap'][nm]['cloud']) for nm in ('clear', 'real', 'cloudy') if nm in r['swap']]
            ax.plot(*zip(*pts), color='#c9c8c3', lw=0.8, zorder=1)
        for nm in ('clear', 'real', 'cloudy'):
            pts = [(r['swap'][nm]['ct_mean'], r['swap'][nm]['cloud']) for r in sw if nm in r['swap']]
            if pts:
                ax.scatter(*zip(*pts), color=cols[nm], s=28, zorder=2, label={'clear': 'clearest donor weather', 'real': 'real target weather', 'cloudy': 'cloudiest donor weather'}[nm])
        ax.set_xlabel('INCA mean cloud cover in the viewshed (%)', fontsize=8, color=INK2)
        ax.set_ylabel('Forecast sky cloud fraction', fontsize=8, color=INK2)
        ax.set_title('Same images and noise, only the target weather swapped (lines join one sample)', fontsize=9, loc='left', color=INK)
        ax.tick_params(labelsize=8, colors=INK2); ax.grid(True, color=GRID)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, 'summary_swap.png'), facecolor=SURF)
        plt.close(fig)
    print('figures in', fig_dir)


def main():
    parser = argparse.ArgumentParser('Impact of the weather input (CFG sweep, weather swap, cloud position)')
    sub = parser.add_subparsers(dest='cmd', required=True)
    generate_args(sub.add_parser('generate', help='Run the model (training env)'))
    p = sub.add_parser('plot', help='Metrics and figures from a generate output folder')
    p.add_argument('dir', type=str)
    p.add_argument('--ray_km', nargs=2, default=[1.0, 8.0], type=float,
                   help='Distance range of the INCA cells averaged per azimuth sector')
    p.add_argument('--sector', default=20.0, type=float, help='Azimuth sector width (degrees)')
    args = parser.parse_args()
    if args.cmd == 'generate':
        run_generate(args)
    else:
        run_plot(args)


if __name__ == '__main__':
    main()
