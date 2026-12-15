"""
Running totals of snowfall, rainfall and potential melt (accumulation.overnight_snow, hourly KENDA)
-> zarr store, for data.accumulation in the config.

The data loader adds the accumulation channels of accumulation.accumulation_channels to every weather time step (the
window since the previous frame of the sample, see Photocast2DDatasetZarr). Computing them per sample would read
3 variables x up to 48 hourly fields per window, so this script runs overnight_snow over the whole record once and
stores, per hour t,
    <VAR>_CUM[t] = sum of the hourly <var> over the valid hours <= t   (mm, float32, dims (datetime, y, x))
    HOURS_CUM[t] = number of valid hours <= t                          (int32, dims (datetime))
for var in snowfall, rainfall, melt (precip = snowfall + rainfall, as p_corr is 1). A window (t0, t1] is then <VAR>_CUM[t1] - <VAR>_CUM[t0], and its coverage
(HOURS_CUM[t1] - HOURS_CUM[t0]) / hours: the same values as accumulation_channels. Hours that overnight_snow skips
(missing KENDA fields) add nothing; NaN cells of valid hours count as 0 (xarray's sum skips them too).

Same datetime / y / x coordinates and chunks (one hour per chunk) as the weather store.

Usage:
    python scripts/accum_to_zarr.py --weather data/weather/kenda/kenda.zarr --out data/weather/kenda/accum.zarr
"""
import argparse
import os
import sys
import time
import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from accumulation import overnight_snow, ACCUM_INPUTS, STORED_VARIABLES, cum_name  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--weather', default='data/weather/kenda/kenda.zarr')
    p.add_argument('--out', default='data/weather/kenda/accum.zarr')
    p.add_argument('--phase_temperature', default='wet_bulb', choices=sorted(ACCUM_INPUTS))
    p.add_argument('--block', default=24 * 7, type=int, help='hours computed and written at a time')
    p.add_argument('--start', default=None, help='first hour to write (default: the start of the weather store; '
                   'a later start only for tests, the totals then start from 0 there)')
    p.add_argument('--hours', default=None, type=int, help='hours to write (default: all; tests)')
    args = p.parse_args()

    weather = xr.open_zarr(args.weather, consolidated=True, chunks=None)[ACCUM_INPUTS[args.phase_temperature]]
    if args.start or args.hours:
        i0 = 0 if args.start is None else int(np.searchsorted(weather['datetime'].values, np.datetime64(pd.Timestamp(args.start))))
        weather = weather.isel(datetime=slice(i0, None if args.hours is None else i0 + args.hours))
    times = pd.DatetimeIndex(weather['datetime'].values)
    assert (np.diff(times.values) == np.timedelta64(1, 'h')).all(), 'the weather store must be a regular hourly series'
    T, H, W = weather.sizes['datetime'], weather.sizes['y'], weather.sizes['x']
    print('{}: {} hours {} .. {}, {} x {} cells, phase temperature {}'.format(
        args.weather, T, times[0], times[-1], H, W, args.phase_temperature))

    totals = {v: np.zeros((H, W), dtype=np.float64) for v in STORED_VARIABLES}
    hours, n_missing, t_start = 0, 0, time.time()
    for i, a in enumerate(range(0, T, args.block)):
        b = min(a + args.block, T)
        block = times[a:b]
        # hours (block[0] - 1h, block[-1]]: exactly the hours of the block
        _, hourly = overnight_snow(weather, block[0] - pd.Timedelta(1, 'h'), block[-1],
                                   phase_temperature=args.phase_temperature, return_hourly=True)
        valid = np.isin(block.values, hourly['datetime'].values)
        n_missing += int((~valid).sum())
        data = {}
        for v in STORED_VARIABLES:
            x = np.zeros((b - a, H, W), dtype=np.float64)
            x[valid] = np.nan_to_num(hourly[v].transpose('datetime', 'y', 'x').values.astype(np.float64), nan=0.0)
            cum = totals[v] + np.cumsum(x, axis=0)
            totals[v] = cum[-1]
            data[cum_name(v)] = (('datetime', 'y', 'x'), cum.astype(np.float32))
        n_cum = hours + np.cumsum(valid.astype(np.int64))
        hours = int(n_cum[-1])
        data['HOURS_CUM'] = (('datetime',), n_cum.astype(np.int32))
        out = xr.Dataset(data, coords={'datetime': block.values, 'y': weather['y'].values, 'x': weather['x'].values})
        # on every block: an append replaces the stored attributes with those of the appended dataset
        out.attrs.update(source=args.weather, phase_temperature=args.phase_temperature, start=str(times[0]),
                         description='running totals of accumulation.overnight_snow over the valid hours <= t (mm)')
        for v in STORED_VARIABLES:
            out[cum_name(v)].attrs['units'] = 'mm'
        if a == 0:
            enc = {k: {'chunks': (1, H, W)} for k in out.data_vars if k != 'HOURS_CUM'}
            out.to_zarr(args.out, mode='w', encoding=enc, consolidated=True)
        else:
            out.to_zarr(args.out, append_dim='datetime', consolidated=True)
        if i % 20 == 0 or b == T:
            print('  {} / {} hours ({:.0f} s)'.format(b, T, time.time() - t_start), flush=True)
    print('Wrote {}: {} valid hours, {} missing; domain totals (mm): {}'.format(
        args.out, hours, n_missing, ', '.join('{} {:.0f}..{:.0f}'.format(v, totals[v].min(), totals[v].max())
                                              for v in STORED_VARIABLES)))


if __name__ == '__main__':
    main()
