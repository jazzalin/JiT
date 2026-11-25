"""Replaces the x256 training images by x512 versions made from the full-resolution (x1024) originals.

The x256 tree (--list_root, e.g. the HPC SSD copy of images/roundshot) defines WHICH files exist: for every image
<camera>/<yyyy>/<mm>/<dd>/<name>.jpeg in it, the original with the same relative path in --src_root (the network
drive; .jpeg or .jpg) is downscaled to height --height (aspect preserved, width = round(w * height / h)) and
written to the same relative path in --out_root. With --out_root equal to --list_root (the default) the x256 file
is replaced in place: each new file is written to a temporary name and atomically renamed over the old one, so an
interrupted run leaves every file either old or new, never truncated.

The encoding matches the x256 set: PIL JPEG, quality 90, 4:2:0 chroma. The originals are decoded at half or
quarter scale through libjpeg's DCT scaling (JPEG draft mode) when that still covers --height, then resized
with Lanczos, which is several times faster than decoding the full image.

Resumable: a file whose output already has the target height is skipped, so the same command can be rerun after
an interruption or to retry failures.

Per camera, a line is appended to <log_dir>/summary.csv, and problems go to <log_dir>/problems.csv:
  missing   no original found (the x256 file is kept as it is)
  failed    the original could not be decoded (e.g. an HTML error page saved as .jpeg); the x256 file is kept
  aspect    new width differs from 2 x the x256 width by more than 2 px (converted anyway, worth a look)
Kept x256 files are upscaled silently by the data loader, so check problems.csv after the run.

Hourly frames only: --hourly converts only the frames taken on the hour (file names ending in _HH00); with
--delete_non_hourly the other (intra-hour) x256 files of the listed cameras are deleted first, which frees most
of the SSD space. Set data.minutes: [0] in config.yml so the data loader skips the intra-hour rows of the camera
CSVs. Deleted files can be recreated from the originals.

Adding months (--months_csv): instead of the files already in --list_root, convert every original in the listed
camera-months of --src_root (<camera>/<yyyy>/<mm>/...), e.g. months missing from the SSD. The CSV needs the
columns camera, year, month (other columns are ignored; edit or filter the rows to choose what to add). Outputs
go to the same relative path under --out_root (default --list_root), always with a .jpeg extension (the training
CSVs' convention; a few originals are .jpg). Files already at the target height are skipped, so it is safe to
rerun and to list months that are partly present. With --cameras as well, only those cameras are taken. Note
that the data loader only uses frames that have rows in the camera CSVs.

Example (in place on the SSD, cameras listed one per line):
    python resize_to_x512.py --cameras cameras.txt \\
        --list_root /ssd/photocast/images/roundshot --src_root /net/photocast/images/roundshot \\
        --workers 32 --log_dir logs/x512
    python resize_to_x512.py ... --dry_run         # only counts files and checks that the originals exist
    python resize_to_x512.py --months_csv months_to_add.csv --hourly \\
        --list_root /ssd/photocast/images/roundshot --src_root /net/photocast/images/roundshot --log_dir logs/add
"""
import argparse
import csv
import os
import re
import sys
import time
from multiprocessing import Pool

from PIL import Image

QUALITY = 90
SUBSAMPLING = 2  # 4:2:0, PIL's default and what the x256 set uses


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cameras', default=None,
                   help='Text file with one camera id per line (# comments allowed); required without --months_csv')
    p.add_argument('--months_csv', default=None,
                   help='CSV with camera, year, month columns: convert the originals of these camera-months')
    p.add_argument('--list_root', required=True, help='x256 images/roundshot tree that defines the files to convert')
    p.add_argument('--src_root', required=True, help='Full-resolution images/roundshot tree (network drive)')
    p.add_argument('--out_root', default=None, help='Output tree (default: --list_root, i.e. replace in place)')
    p.add_argument('--height', default=512, type=int)
    p.add_argument('--workers', default=16, type=int)
    p.add_argument('--log_dir', default='logs/resize_x512')
    p.add_argument('--limit', default=0, type=int, help='Convert at most this many files per camera (for a test)')
    p.add_argument('--dry_run', action='store_true', help='List files and check the originals exist, write nothing')
    p.add_argument('--hourly', action='store_true', help='Only convert frames taken on the hour (_HH00 file names)')
    p.add_argument('--delete_non_hourly', action='store_true',
                   help='With --hourly: delete the intra-hour x256 files of the listed cameras (in --list_root)')
    return p.parse_args()


def list_images(cam_dir):
    out = []
    for dirpath, _, files in os.walk(cam_dir):
        for f in files:
            if f.lower().endswith(('.jpeg', '.jpg')):
                out.append(os.path.join(dirpath, f))
    return sorted(out)


HHMM = re.compile(r'_(\d{2})(\d{2})$')


def is_hourly(rel):
    m = HHMM.search(os.path.splitext(os.path.basename(rel))[0])
    return m is not None and m.group(2) == '00'


def find_source(src_root, rel):
    stem = os.path.splitext(os.path.join(src_root, rel))[0]
    for ext in ('.jpeg', '.jpg', '.JPEG', '.JPG'):
        if os.path.exists(stem + ext):
            return stem + ext
    return None


def output_height(path):
    try:
        with Image.open(path) as im:
            return im.size[1], im.size[0]
    except Exception:
        return None, None


def read_months(path):
    """{camera: [(yyyy, mm), ...]} from a CSV with camera, year, month columns"""
    months = {}
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        missing = {'camera', 'year', 'month'} - set(reader.fieldnames or [])
        assert not missing, '{} lacks the columns {}'.format(path, sorted(missing))
        for row in reader:
            cam = row['camera'].strip()
            if cam:
                ym = ('{:04d}'.format(int(row['year'])), '{:02d}'.format(int(row['month'])))
                months.setdefault(cam, [])
                if ym not in months[cam]:
                    months[cam].append(ym)
    return months


def list_month_sources(src_root, cam, months):
    """Relative output paths (.jpeg) of the originals in the camera-months, one per frame"""
    rels = {}
    for y, m in months:
        for p in list_images(os.path.join(src_root, cam, y, m)):
            rel = os.path.splitext(os.path.relpath(p, src_root))[0] + '.jpeg'
            rels[rel] = True  # a frame stored as both .jpg and .jpeg counts once
    return sorted(rels)


def convert(job):
    """Returns (status, rel, detail); status in done, skipped, missing, failed, aspect"""
    rel, list_root, src_root, out_root, height, dry_run = job
    dst = os.path.join(out_root, rel)
    old_h, old_w = output_height(os.path.join(list_root, rel))
    if old_h == height and out_root == list_root:
        return 'skipped', rel, ''
    if out_root != list_root and os.path.exists(dst) and output_height(dst)[0] == height:
        return 'skipped', rel, ''
    src = find_source(src_root, rel)
    if src is None:
        return 'missing', rel, ''
    if dry_run:
        return 'done', rel, ''
    try:
        with Image.open(src) as im:
            w, h = im.size
            new_w = round(w * height / h)
            im.draft('RGB', (new_w, height))  # DCT-domain downscale by 1/2, 1/4 or 1/8, never below the target
            im = im.convert('RGB')
            if im.size != (new_w, height):
                im = im.resize((new_w, height), Image.LANCZOS)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + '.tmp_x{}'.format(height)
        im.save(tmp, 'JPEG', quality=QUALITY, subsampling=SUBSAMPLING)
        os.replace(tmp, dst)
    except Exception as e:
        try:
            os.remove(dst + '.tmp_x{}'.format(height))
        except OSError:
            pass
        return 'failed', rel, '{}: {}'.format(type(e).__name__, e)[:200]
    # the x256 set is an exact downscale of the originals: its width should be half the new width
    if old_w and old_h and old_h != height and abs(new_w - old_w * height / old_h) > 2:
        return 'aspect', rel, 'old {}x{} new {}x{}'.format(old_w, old_h, new_w, height)
    return 'done', rel, ''


def main():
    a = get_args()
    assert a.hourly or not a.delete_non_hourly, '--delete_non_hourly needs --hourly'
    assert a.cameras or a.months_csv, 'give --cameras, --months_csv or both'
    assert not (a.months_csv and a.delete_non_hourly), '--delete_non_hourly only applies to the files in --list_root'
    out_root = a.out_root or a.list_root
    cameras = None
    if a.cameras:
        cameras = [l.split('#')[0].strip() for l in open(a.cameras)]
        cameras = [c for c in cameras if c]
    months = read_months(a.months_csv) if a.months_csv else None
    if months is not None:
        cameras = [c for c in months if cameras is None or c in cameras]
        print('{}: {} camera-months of {} cameras'.format(a.months_csv, sum(len(months[c]) for c in cameras),
                                                         len(cameras)), flush=True)
    os.makedirs(a.log_dir, exist_ok=True)
    summary_path, problems_path = os.path.join(a.log_dir, 'summary.csv'), os.path.join(a.log_dir, 'problems.csv')
    new_summary = not os.path.exists(summary_path)
    summary_f, problems_f = open(summary_path, 'a', newline=''), open(problems_path, 'a', newline='')
    summary, problems = csv.writer(summary_f), csv.writer(problems_f)
    if new_summary:
        summary.writerow(['camera', 'files', 'done', 'skipped', 'missing', 'failed', 'aspect', 'non_hourly',
                          'deleted', 'seconds', 'dry_run'])
    print('{} cameras | list {} | src {} | out {}{}{}{}'.format(
        len(cameras), a.list_root, a.src_root, out_root, ' | hourly only' if a.hourly else '',
        ' | deleting intra-hour x256 files' if a.delete_non_hourly else '', ' | DRY RUN' if a.dry_run else ''), flush=True)
    t_all = time.time()
    totals = dict(files=0, done=0, skipped=0, missing=0, failed=0, aspect=0, non_hourly=0, deleted=0)
    with Pool(a.workers) as pool:
        for i, cam in enumerate(cameras):
            cam_dir = os.path.join(a.list_root, cam)
            if months is None and not os.path.isdir(cam_dir):
                print('[{}/{}] {}: not in --list_root, skipped'.format(i + 1, len(cameras), cam), flush=True)
                problems.writerow([cam, '', 'no_camera_dir', ''])
                continue
            if not os.path.isdir(os.path.join(a.src_root, cam)):
                print('[{}/{}] {}: not in --src_root, skipped'.format(i + 1, len(cameras), cam), flush=True)
                problems.writerow([cam, '', 'no_source_dir', ''])
                continue
            t0 = time.time()
            if months is None:
                rels = [os.path.relpath(p, a.list_root) for p in list_images(cam_dir)]
            else:
                rels = list_month_sources(a.src_root, cam, months[cam])
            counts = dict(done=0, skipped=0, missing=0, failed=0, aspect=0, non_hourly=0, deleted=0)
            if a.hourly:
                other = [r for r in rels if not is_hourly(r)]
                rels = [r for r in rels if is_hourly(r)]
                counts['non_hourly'] = len(other)
                if a.delete_non_hourly and not a.dry_run:
                    for r in other:
                        try:
                            os.remove(os.path.join(a.list_root, r))
                            counts['deleted'] += 1
                        except OSError as e:
                            problems.writerow([cam, r, 'delete_failed', str(e)[:200]])
            if a.limit:
                rels = rels[:a.limit]
            jobs = ((r, a.list_root, a.src_root, out_root, a.height, a.dry_run) for r in rels)
            for status, rel, detail in pool.imap_unordered(convert, jobs, chunksize=16):
                counts[status] += 1
                if status in ('missing', 'failed', 'aspect'):
                    problems.writerow([cam, rel, status, detail])
            dt = time.time() - t0
            summary.writerow([cam, len(rels)] + [counts[k] for k in ('done', 'skipped', 'missing', 'failed', 'aspect',
                                                                       'non_hourly', 'deleted')]
                             + [round(dt), int(a.dry_run)])
            summary_f.flush(); problems_f.flush()
            totals['files'] += len(rels)
            for k in counts:
                totals[k] += counts[k]
            print('[{}/{}] {}: {} files, {} done, {} skipped, {} missing, {} failed, {} aspect{} | {:.0f}s ({:.0f} files/s)'
                  .format(i + 1, len(cameras), cam, len(rels), counts['done'], counts['skipped'], counts['missing'],
                          counts['failed'], counts['aspect'],
                          ' | {} intra-hour, {} deleted'.format(counts['non_hourly'], counts['deleted']) if a.hourly else '',
                          dt, len(rels) / max(dt, 1e-6)), flush=True)
    print('total: {} | {:.1f} h'.format(', '.join('{} {}'.format(v, k) for k, v in totals.items()),
                                        (time.time() - t_all) / 3600), flush=True)
    summary_f.close(); problems_f.close()
    return 1 if totals['failed'] or totals['missing'] else 0


if __name__ == '__main__':
    sys.exit(main())
