"""
Snowfall, rainfall and potential melt accumulated between two frames, from hourly KENDA fields (Magnusson et al., 2014).

overnight_snow and accumulation_channels compute a window directly from the hourly fields. The data loader does not
call them per sample (up to 3 variables x 48 hourly reads per window): scripts/accum_to_zarr.py runs overnight_snow
over the whole record and stores running totals, and the loader takes any window (t0, t1] as the difference of two
totals (Photocast2DDatasetZarr, accum), which gives the same values as accumulation_channels.
"""
import numpy as np
import pandas as pd
import xarray as xr


def wet_bulb_temperature(t_c, td_c):
    """Wet-bulb temperature (°C) from air and dew point temperature (°C), Stull (2011) approximation.

    Relative humidity is derived with the Magnus formula. Valid for RH 5-99 % and T -20..50 °C (error < 1 °C);
    outside that range it is still a smooth, monotonic proxy, which is all the snowfall partition needs.
    """
    rh = 100 * np.exp(17.625 * td_c / (243.04 + td_c) - 17.625 * t_c / (243.04 + t_c))
    rh = np.clip(rh, 1, 100)
    return (t_c * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t_c + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def overnight_snow(weather, t0, t1, bbox=None, phase_temperature="air", t_base=1.0, m_p=1.24, p_corr=1.0,
                   mf_min=0.5, mf_max=3.9, t_melt=0.0, m_m=0.5, return_hourly=False):
    """Snowfall, rainfall and potential melt accumulated between two frames, from hourly KENDA fields.

    Follows Magnusson et al. (2014, WRR, doi:10.1002/2014WR015302):
      eq. 10  snowfall   Ps = P * p_corr / (1 + exp((T - t_base) / m_p))
      eq. 11  melt       M  = MF * m_m * (Tm + ln(1 + exp(-Tm))),  Tm = (T - t_melt) / m_m
      eq. 12  melt factor MF = (mf_min + mf_max)/2 + (mf_max - mf_min)/2 * sin(2 pi n / 365), n = days since 21 March
    The paper's parameters were fitted on daily values (daily mean T, mm/d); here they are applied hourly, with MF
    divided by 24. p_corr defaults to 1: the paper's ~1.2 corrects rain-gauge undercatch, which a model analysis
    does not have. Melt is a *potential* (energy available to melt snow): it is not capped by the snowpack, which is
    unknown here, and it can be non-zero on snow-free ground.

    Hours in (t0, t1] are summed: TOT_PREC_1H at hour h is the precipitation of the hour ending at h, and the state at
    t0 is already visible in the frame at t0. Hours whose fields are missing (never-written KENDA chunks, read as NaN)
    are skipped and counted in n_missing.

    Args:
        weather: xr.Dataset with T_2M and TD_2M in K and TOT_PREC_1H in m (as in kenda.zarr), dims (datetime, y, x).
        t0, t1: start (exclusive) and end (inclusive) times, UTC.
        bbox: optional [x_min, y_min, x_max, y_max] in the dataset's coordinates (LV03) to crop to.
        phase_temperature: "air" (T_2M, as in the paper) or "wet_bulb" (from T_2M and TD_2M).
        return_hourly: also return the hourly fields (dims datetime, y, x).

    Returns:
        xr.Dataset with snowfall, rainfall, precip, melt (all mm of water equivalent, per grid cell), and the scalars
        n_hours and n_missing.
    """
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    variables = ["T_2M", "TOT_PREC_1H"] + (["TD_2M"] if phase_temperature == "wet_bulb" else [])
    ds = weather[variables].sel(datetime=slice(t0 + pd.Timedelta(seconds=1), t1))
    if bbox is not None:
        y_slice = slice(bbox[1], bbox[3]) if ds.y[0] < ds.y[-1] else slice(bbox[3], bbox[1])
        ds = ds.sel(x=slice(bbox[0], bbox[2]), y=y_slice)
    ds = ds.load()

    missing = ds["T_2M"].isnull().all(("y", "x")) | ds["TOT_PREC_1H"].isnull().all(("y", "x"))
    ds = ds.sel(datetime=~missing)

    t_air = ds["T_2M"] - 273.15
    t_phase = t_air if phase_temperature == "air" else wet_bulb_temperature(t_air, ds["TD_2M"] - 273.15)
    precip = (ds["TOT_PREC_1H"] * 1000).clip(min=0)  # m -> mm; KENDA has tiny negative values
    snow_frac = 1 / (1 + np.exp((t_phase - t_base) / m_p))
    snowfall = precip * p_corr * snow_frac
    rainfall = precip * (1 - snow_frac)

    days = (ds["datetime"].dt.dayofyear - 80) % 365  # days since 21 March
    mf = (mf_min + mf_max) / 2 + (mf_max - mf_min) / 2 * np.sin(2 * np.pi * days / 365)
    tm = (t_air - t_melt) / m_m
    melt = mf / 24 * m_m * (tm + np.log1p(np.exp(-tm)))

    out = xr.Dataset({
        "snowfall": snowfall.sum("datetime"),
        "rainfall": rainfall.sum("datetime"),
        "precip": precip.sum("datetime"),
        "melt": melt.sum("datetime"),
    })
    for v, unit in [("snowfall", "mm SWE"), ("rainfall", "mm"), ("precip", "mm"), ("melt", "mm SWE (potential)")]:
        out[v].attrs["units"] = unit
    out["n_hours"] = int(ds.sizes["datetime"])
    out["n_missing"] = int(missing.sum())
    out.attrs.update(t0=str(t0), t1=str(t1), phase_temperature=phase_temperature)
    if return_hourly:
        hourly = xr.Dataset({"t_air": t_air, "t_phase": t_phase, "precip": precip, "snowfall": snowfall,
                             "rainfall": rainfall, "melt": melt})
        return out, hourly
    return out


ACCUM_INPUTS = {"air": ["T_2M", "TOT_PREC_1H"], "wet_bulb": ["T_2M", "TD_2M", "TOT_PREC_1H"]}


def accumulation_channels(weather, t0, t1, variables, stats, phase_temperature="wet_bulb"):
    """Normalised accumulation channels for the window (t0, t1]: one per variable of overnight_snow, then coverage.

    Each variable (snowfall, rainfall, precip or melt, in mm) becomes log1p(mm), standardised with stats[variable]
    = (mean, std) of log1p(mm), computed for the window length used in training (see scripts/accum_stats.py).
    Coverage is the share of the window's hours with KENDA fields; when no hour is available, the variables are set
    to 0 (their mean), so the model sees "unknown" rather than "dry".

    Args:
        weather: xr.Dataset with the inputs of overnight_snow (ACCUM_INPUTS), dims (datetime, y, x), already cropped.
        t0, t1: window start (exclusive) and end (inclusive), UTC.
        variables: accumulation variables to return, e.g. ["snowfall", "rainfall", "melt"].
        stats: {variable: (mean, std)} of log1p(mm).
        phase_temperature: "air" or "wet_bulb", as in overnight_snow.

    Returns:
        np.ndarray (len(variables) + 1, y, x), float32, in the dataset's y order (not flipped).
    """
    t0, t1 = pd.Timestamp(t0), pd.Timestamp(t1)
    acc = overnight_snow(weather, t0, t1, phase_temperature=phase_temperature)
    n_expected = len(pd.date_range(t0.floor("h") + pd.Timedelta(hours=1), t1, freq="h"))
    coverage = acc["n_hours"].item() / n_expected if n_expected > 0 else 0.0

    shape = (weather.sizes["y"], weather.sizes["x"])
    out = np.zeros((len(variables) + 1,) + shape, dtype=np.float32)
    if coverage > 0:
        for i, v in enumerate(variables):
            mean, std = stats[v]
            mm = np.nan_to_num(acc[v].transpose("y", "x").values, nan=0.0).clip(min=0)
            out[i] = (np.log1p(mm) - mean) / std
    out[-1] = coverage
    return out


# Running totals (scripts/accum_to_zarr.py): <VAR>_CUM[t] = sum of the hourly <var> over the valid hours <= t (mm),
# HOURS_CUM[t] = number of valid hours <= t. A window (t0, t1] is the difference of the totals at t1 and t0.
# precip is not stored: with p_corr = 1 (the build default) it is snowfall + rainfall.
ACCUM_VARIABLES = ("snowfall", "rainfall", "precip", "melt")
STORED_VARIABLES = ("snowfall", "rainfall", "melt")


def cum_name(variable):
    return variable.upper() + "_CUM"


def channels_from_totals(start, end, n_expected, variables, stats):
    """accumulation_channels from running totals: start / end are {variable: (y, x) total in mm, "hours": valid hours}
    at the window's start and end, n_expected the hours in the window. Returns (len(variables) + 1, y, x) float32."""
    shape = next(iter(end[v] for v in variables)).shape
    out = np.zeros((len(variables) + 1,) + shape, dtype=np.float32)
    coverage = (end["hours"] - start["hours"]) / n_expected if n_expected > 0 else 0.0
    if coverage > 0:
        for i, v in enumerate(variables):
            mean, std = stats[v]
            mm = np.clip(np.nan_to_num(end[v] - start[v], nan=0.0), 0, None)
            out[i] = (np.log1p(mm) - mean) / std
    out[-1] = coverage
    return out
