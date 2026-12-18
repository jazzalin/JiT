"""
DEM (netCDF, Swiss CH1903/LV03 grid) -> zarr store on the cells of the weather grid, for data.dem in the config.

The data loader cuts the DEM crop around each camera with the same bounding box as the weather crop and appends it as
an extra weather channel, so the DEM must sit on exactly the same x / y cell centres as the weather zarr. This script
reindexes it onto those cells (nearest cell within half a cell; cells outside the DEM stay NaN, the loader sets them
to 0 m) and writes a DataArray "DEM" (float32 metres, dims (y, x), both coordinates ascending like the weather).

The netCDF4 module of the jit environment is built against numpy 1.x and fails to import with numpy 2, so the
netCDF file is read with h5py when xarray cannot open it (netCDF4 files are HDF5). Without h5py in the environment:
    pip install --target /tmp/h5lib h5py && PYTHONPATH=/tmp/h5lib python scripts/dem_to_zarr.py

Usage:
    python scripts/dem_to_zarr.py --dem data/weather/inca/DEM_1000m_CH03.nc \\
        --grid data/weather/kenda/kenda.zarr --out data/weather/kenda/dem.zarr
"""
import argparse
import numpy as np
import xarray as xr

X_NAMES, Y_NAMES = ('chx', 'x', 'lon_ch', 'easting'), ('chy', 'y', 'lat_ch', 'northing')


def read_dem(path, var):
    """(values (y, x) float32, x, y) of the DEM file"""
    try:
        ds = xr.open_dataset(path)
        da = ds[var]
        xd = next(d for d in da.dims if d in X_NAMES)
        yd = next(d for d in da.dims if d in Y_NAMES)
        da = da.transpose(yd, xd)
        return da.values.astype(np.float32), da[xd].values, da[yd].values
    except (ImportError, ValueError, OSError) as e:
        print('xarray could not open {} ({}), reading it with h5py'.format(path, e))
    import h5py
    with h5py.File(path, 'r') as f:
        d = f[var]
        dims = [f[dl[0]].name.lstrip('/') for dl in d.attrs['DIMENSION_LIST']] if 'DIMENSION_LIST' in d.attrs else None
        values = d[()].astype(np.float32)
        fill = d.attrs.get('_FillValue')
        if fill is not None:
            values[values == np.asarray(fill).astype(np.float32).item()] = np.nan
        scale, offset = d.attrs.get('scale_factor'), d.attrs.get('add_offset')
        if scale is not None:
            values = values * float(np.asarray(scale).item())
        if offset is not None:
            values = values + float(np.asarray(offset).item())
        if dims is None:
            dims = [next(n for n in names if n in f) for names in (Y_NAMES, X_NAMES)]
        assert len(dims) == 2, 'expected a 2D DEM, got dims {}'.format(dims)
        if dims[0] in X_NAMES:
            values, dims = values.T, dims[::-1]
        return values, f[dims[1]][()], f[dims[0]][()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dem', default='data/weather/inca/DEM_1000m_CH03.nc')
    p.add_argument('--var', default='DEM')
    p.add_argument('--grid', default='data/weather/kenda/kenda.zarr', help='weather zarr whose x / y cells to use')
    p.add_argument('--out', default='data/weather/kenda/dem.zarr')
    args = p.parse_args()

    values, x, y = read_dem(args.dem, args.var)
    print('DEM {}: {} x {} cells, x {:.0f}..{:.0f}, y {:.0f}..{:.0f}, {:.0f}..{:.0f} m, {:.1%} NaN'.format(
        args.dem, len(y), len(x), x.min(), x.max(), y.min(), y.max(), np.nanmin(values), np.nanmax(values),
        np.isnan(values).mean()))
    dem = xr.DataArray(values, dims=('y', 'x'), coords={'x': x.astype(np.float64), 'y': y.astype(np.float64)})
    dem = dem.sortby('x').sortby('y')

    grid = xr.open_zarr(args.grid, consolidated=True)
    gx, gy = grid['x'].values, grid['y'].values
    tol = 0.5 * min(np.abs(np.diff(gx)).min(), np.abs(np.diff(gy)).min())
    out = dem.reindex(x=gx.astype(np.float64), y=gy.astype(np.float64), method='nearest', tolerance=tol)
    out = out.assign_coords(x=gx, y=gy).astype(np.float32).rename('DEM')
    out.attrs.update(units='m', source=args.dem, grid=args.grid)
    print('On the grid of {}: {} x {} cells, {:.1%} without elevation (outside the DEM)'.format(
        args.grid, len(gy), len(gx), float(np.isnan(out.values).mean())))
    out.to_dataset().to_zarr(args.out, mode='w', consolidated=True)
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
