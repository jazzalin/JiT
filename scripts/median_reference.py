"""
Fallback reference frames: per camera and hour of day, the pixel-wise median of the hourly frames at that hour over
the window_days before an anchor date. Anchors lie on a fixed grid (every step_days from --epoch, the same for every
camera), and the window [anchor - window_days, anchor) is strictly before the anchor, so a sample whose I0 is at or
after the anchor only sees frames from its past (the loader takes the latest anchor <= I0 at the target's hour).

Outputs, under --out_dir (default <root>/images/references_median):
  <cam>/<anchor YYYY-MM-DD>_<HH>.jpeg   median frame (JPEG q90 4:2:0, like the x512 images)
  <cam>.csv                             index: anchor, hour, path (relative to --root, like the camera CSVs),
                                        n_frames, first, last (times of the oldest / newest frame used), height, width
  summary.csv, problems.csv             per camera counts; frames that failed to decode, windows too small to use

A camera whose <cam>.csv exists is skipped (rerun with --overwrite to redo it), so an interrupted run can be resumed.
Frames: every on-the-hour .jpeg/.jpg under <src_root>/images/roundshot/<cam>/YYYY/MM/DD (src_root defaults to root)
that decodes (HTML pages saved as .jpeg fail and are logged). With --height, every frame is first downscaled to that
height as resize_to_x512.py does (width round(w * height / h), JPEG draft mode then Lanczos), so medians from the
x1024 originals match the x512 training images. Frames whose size differs from the window's most common size are
resized to it. --shard i/n processes every n-th camera from the i-th (0-based), to split the cameras across jobs.

Example:
  python median_reference.py --root ./photocast_data --config config.yml            # train + val cameras
  python median_reference.py --root ./photocast_data --cameras 452f0c16... --dry_run
  # from the x1024 originals (every month, not only those on the SSD), downscaled to the x512 training size
  python median_reference.py --root ./photocast_data --src_root /mnt/photocast/data --height 512 --config config.yml
"""
import argparse
import csv
import glob
import os
import re
import sys
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fnn
from PIL import Image

QUALITY = 90
SUBSAMPLING = 2  # 4:2:0, as the x512 images
NAME_RE = re.compile(r'_(\d{4}-\d{2}-\d{2})_(\d{2})(\d{2})\.jpe?g$')


def list_frames(root, cam):
    """On-the-hour frames of a camera: DataFrame time, path (relative to root), sorted by time"""
    files = glob.glob(os.path.join(root, 'images', 'roundshot', cam, '[0-9]' * 4, '*', '*', '*.jp*g'))
    rows = []
    for f in files:
        m = NAME_RE.search(f)
        if m is None or m.group(3) != '00':
            continue
        rows.append((pd.Timestamp(f'{m.group(1)} {m.group(2)}:00'), os.path.relpath(f, root)))
    df = pd.DataFrame(rows, columns=['time', 'path'])
    return df.drop_duplicates('time').sort_values('time').reset_index(drop=True)


def anchors_for(times, epoch, step_days, window_days):
    """Anchor dates on the fixed grid from the first one whose window holds a frame to the one after the last frame"""
    step = pd.Timedelta(days=step_days)
    first = times.min().normalize() + pd.Timedelta(days=1)
    last = times.max().normalize() + step
    k0 = int(np.ceil((first - epoch) / step))
    k1 = int(np.ceil((last - epoch) / step))
    return [epoch + k * step for k in range(k0, k1 + 1)]


def decode(path, height=None):
    try:
        with Image.open(path) as im:
            if height is not None and im.height != height:
                w = round(im.width * height / im.height)
                im.draft('RGB', (w, height))  # DCT-domain downscale by 1/2, 1/4 or 1/8, never below the target
                im = im.convert('RGB')
                if im.size != (w, height):
                    im = im.resize((w, height), Image.LANCZOS)
                return np.array(im)
            return np.array(im.convert("RGB"))
    except Exception as e:  # HTML pages saved as .jpeg, truncated files
        return e


def save_jpeg(arr, path):
    tmp = path + '.tmp'
    Image.fromarray(arr).save(tmp, 'JPEG', quality=QUALITY, subsampling=SUBSAMPLING)
    os.replace(tmp, path)


def process_camera(cam, args, pool, device, problems):
    frames = list_frames(args.src_root, cam)
    if frames.empty:
        problems.append((cam, '', '', 'no_frames'))
        return dict(cam=cam, frames=0, medians=0, skipped_windows=0, failed=0)
    epoch = pd.Timestamp(args.epoch)
    window = pd.Timedelta(days=args.window_days)
    anchors = anchors_for(frames.time, epoch, args.step_days, args.window_days)
    if args.start:
        anchors = [a for a in anchors if a >= pd.Timestamp(args.start)]
    if args.end:
        anchors = [a for a in anchors if a <= pd.Timestamp(args.end)]
    hours = sorted(frames.time.dt.hour.unique())
    if args.dry_run:
        n = sum(1 for h in hours for a in anchors
                if ((frames.time.dt.hour == h) & (frames.time >= a - window) & (frames.time < a)).sum() >= args.min_frames)
        print(f'{cam}: {len(frames)} hourly frames, hours {hours[0]:02d}-{hours[-1]:02d}, '
              f'{len(anchors)} anchors {anchors[0].date()}..{anchors[-1].date()}, {n} medians')
        return dict(cam=cam, frames=len(frames), medians=n, skipped_windows=0, failed=0)

    cam_dir = os.path.join(args.out_dir, cam)
    os.makedirs(cam_dir, exist_ok=True)
    index, writes = [], []
    n_failed = n_skipped = 0
    for h in hours:
        fh = frames[frames.time.dt.hour == h].reset_index(drop=True)
        t = fh.time.to_numpy()
        # decode each frame once: futures submitted ahead, decoded frames kept on the device while in a window
        futures, cache = OrderedDict(), OrderedDict()
        next_submit = 0
        for a in anchors:
            lo = int(np.searchsorted(t, np.datetime64(a - window), 'left'))
            hi = int(np.searchsorted(t, np.datetime64(a), 'left'))
            while next_submit < len(fh) and next_submit < hi + args.prefetch:
                futures[next_submit] = pool.submit(decode, os.path.join(args.src_root, fh.path[next_submit]),
                                                       args.height)
                next_submit += 1
            for i in list(cache):
                if i < lo:
                    del cache[i]
            for i in range(lo, hi):
                if i in cache or i not in futures:
                    continue
                img = futures.pop(i).result()
                if isinstance(img, Exception):
                    problems.append((cam, fh.time[i], fh.path[i], f'decode_failed: {type(img).__name__}'))
                    n_failed += 1
                    cache[i] = None
                else:
                    cache[i] = torch.from_numpy(img).to(device)
            for i in [i for i in futures if i < lo]:  # frames that fell out of every window before being needed
                futures.pop(i)
            used = [i for i in range(lo, hi) if cache.get(i) is not None]
            if len(used) < args.min_frames:
                if hi > lo:
                    n_skipped += 1
                continue
            sizes = Counter(tuple(cache[i].shape[:2]) for i in used)
            H, W = sizes.most_common(1)[0][0]
            stack = []
            for i in used:
                x = cache[i]
                if tuple(x.shape[:2]) != (H, W):
                    x = Fnn.interpolate(x.permute(2, 0, 1)[None].float(), size=(H, W), mode='bilinear',
                                        antialias=True, align_corners=False)[0].round().clamp(0, 255)
                    x = x.to(torch.uint8).permute(1, 2, 0)
                stack.append(x)
            med = torch.stack(stack).median(dim=0).values.cpu().numpy()  # lower median for an even count
            name = f'{a.date()}_{h:02d}.jpeg'
            out = os.path.join(cam_dir, name)
            writes.append(pool.submit(save_jpeg, med, out))
            index.append(dict(anchor=a.date(), hour=h, path=os.path.relpath(out, args.root), n_frames=len(used),
                              first=fh.time[used[0]], last=fh.time[used[-1]], height=H, width=W))
        for f in futures.values():
            f.cancel()
    for w in writes:
        w.result()
    pd.DataFrame(index, columns=['anchor', 'hour', 'path', 'n_frames', 'first', 'last', 'height', 'width']) \
        .to_csv(os.path.join(args.out_dir, f'{cam}.csv'), index=False)  # written last: marks the camera as done
    return dict(cam=cam, frames=len(frames), medians=len(index), skipped_windows=n_skipped, failed=n_failed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='image root (holds images/roundshot), e.g. ./photocast_data')
    p.add_argument('--config', help='take the cameras from data.train and data.val of this config')
    p.add_argument('--cameras', nargs='*', help='camera ids (in addition to --config)')
    p.add_argument('--src_root', help='where the frames are read from (holds images/roundshot), default --root; '
                                      'e.g. /mnt/photocast/data for the x1024 originals')
    p.add_argument('--height', type=int, help='downscale every frame to this height first (e.g. 512), default: as is')
    p.add_argument('--shard', default='0/1', help='i/n: process cameras i, i+n, i+2n, ... (0-based)')
    p.add_argument('--out_dir', help='default <root>/images/references_median')
    p.add_argument('--window_days', type=float, default=30)
    p.add_argument('--step_days', type=float, default=7, help='spacing of the anchor dates')
    p.add_argument('--epoch', default='2024-01-01', help='origin of the anchor grid')
    p.add_argument('--start', help='first anchor date to compute (default: from the data)')
    p.add_argument('--end', help='last anchor date to compute (default: from the data)')
    p.add_argument('--min_frames', type=int, default=5, help='fewer frames in a window: no median')
    p.add_argument('--workers', type=int, default=16, help='threads decoding / encoding JPEGs')
    p.add_argument('--prefetch', type=int, default=48, help='frames decoded ahead of the current window')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--overwrite', action='store_true', help='redo cameras that already have an index')
    p.add_argument('--dry_run', action='store_true', help='count frames and medians, write nothing')
    args = p.parse_args()

    cams = list(args.cameras or [])
    if args.config:
        import yaml
        d = yaml.safe_load(open(args.config))['data']
        cams += list(d.get('train') or []) + list(d.get('val') or [])
    cams = list(dict.fromkeys(cams))
    if not cams:
        sys.exit('no cameras: pass --config and/or --cameras')
    i, n = (int(x) for x in args.shard.split('/'))
    cams = cams[i::n]
    args.src_root = args.src_root or args.root
    args.out_dir = args.out_dir or os.path.join(args.root, 'images', 'references_median')
    os.makedirs(args.out_dir, exist_ok=True)
    if args.device == 'cpu':
        torch.set_num_threads(max(1, os.cpu_count() // 2))
    print(f'{len(cams)} cameras (shard {args.shard}), window {args.window_days} d, step {args.step_days} d, '
          f'device {args.device}, frames from {args.src_root}' + (f' at height {args.height}' if args.height else '')
          + f', out {args.out_dir}')

    tag = '' if args.shard == '0/1' else '_shard{}of{}'.format(i, n)  # one log per shard: no concurrent appends
    summary_path = os.path.join(args.out_dir, f'summary{tag}.csv')
    problems_path = os.path.join(args.out_dir, f'problems{tag}.csv')
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for k, cam in enumerate(cams):
            if not args.dry_run and not args.overwrite and os.path.exists(os.path.join(args.out_dir, f'{cam}.csv')):
                print(f'[{k + 1}/{len(cams)}] {cam}: done already, skipped')
                continue
            t0 = time.time()
            problems = []
            try:
                res = process_camera(cam, args, pool, args.device, problems)
            except Exception as e:
                problems.append((cam, '', '', f'error: {e!r}'))
                res = dict(cam=cam, frames=0, medians=0, skipped_windows=0, failed=0)
                print(f'[{k + 1}/{len(cams)}] {cam}: ERROR {e!r}')
            total += res['medians']
            if args.dry_run:
                continue
            res['seconds'] = round(time.time() - t0, 1)
            print(f"[{k + 1}/{len(cams)}] {cam}: {res['medians']} medians from {res['frames']} frames, "
                  f"{res['failed']} failed, {res['skipped_windows']} windows < {args.min_frames} frames, "
                  f"{res['seconds']:.0f}s")
            for path, rows, header in [(summary_path, [res], list(res)),
                                       (problems_path, [dict(zip(['cam', 'time', 'path', 'problem'], r)) for r in problems],
                                        ['cam', 'time', 'path', 'problem'])]:
                if not rows:
                    continue
                new = not os.path.exists(path)
                with open(path, 'a', newline='') as f:
                    w = csv.DictWriter(f, fieldnames=header)
                    if new:
                        w.writeheader()
                    w.writerows(rows)
    print(f'{total} medians' + (' (dry run)' if args.dry_run else ''))


if __name__ == '__main__':
    main()
