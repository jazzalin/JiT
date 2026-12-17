import torch
from torchvision.transforms import v2
import torchvision.transforms.v2.functional as F
from torchvision import tv_tensors
from torch.utils.data import Dataset, DataLoader
from PIL import Image as Img
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from pyproj import Transformer
import pandas as pd
import numpy as np
import xarray as xr
from tqdm import tqdm
import os
from accumulation import channels_from_totals, cum_name

DEM_MIN, DEM_MAX = 0.0, 4545.0  # metres, global DEM scaling (highest Swiss summit about 4634 m, at 1 km cells 4545 m)


def normalize_dem(dem, dem_min=DEM_MIN, dem_max=DEM_MAX):
    """Apply global normalization to DEM"""

    norm_dem = (dem - dem_min) / (dem_max - dem_min)
    return norm_dem

def normalize_weather(w, w_stats):
    """Apply global normalization to weather, appending a NaN mask channel"""

    N, H, W = w.shape
    w_stats = torch.Tensor(w_stats)
    norm_w = w.reshape(N, -1)
    norm_w = (norm_w - w_stats[:, [0]]) / w_stats[:, [1]]
    norm_w = norm_w.reshape(N, H, W)

    nan_mask = torch.isnan(norm_w).any(axis=0)
    norm_w = norm_w.nan_to_num(0)
    norm_w = torch.concat([norm_w, nan_mask[None]], axis=0)

    return norm_w

def get_local_coordinates(coords, src_crs="4326", dst_crs="21781"):
    """
    Convert GPS coordinates to local coordinate reference system

    Args:
        coords (ndarray): GPS coordinates (in EPSG:4326 by default)
    """

    transformer = Transformer.from_crs(src_crs, dst_crs)
    xy_coords = transformer.transform(coords[:, 0], coords[:, 1])

    return np.array(xy_coords).T

def solar_elevation(times_utc, lat, lon):
    """Approximate solar elevation in degrees (NOAA formulation, accurate to well under a degree). The image times
    are UTC (checked against the clear-score indexes)."""
    t = pd.DatetimeIndex(times_utc)
    doy = t.dayofyear.values
    hour = t.hour.values + t.minute.values / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                       - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    ha = np.radians((hour * 60 + eqtime + 4 * lon) / 4 - 180)
    phi = np.radians(lat)
    cos_zen = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(ha)
    return 90 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))


def generate_training_three_tuples(dataset, lead_times=[0, 360], lead_time_interval=10, weighted=False, reference_times=[(-1, "D")],
                                   lead_weights=None, prev_offset=1440, min_sun_elev=None):
    """
    Generate 3-tuples comprising:
    - a conditioning image It_prev prev_offset minutes before the target time (24h by default: same time of day,
      for the light and shadows; 48h for +24h models, whose I0 is already 24h before the target)
    - a conditioning image I0 lead_time before the target time
    - the image at the target time
    for every lead time from lead_times[0] to lead_times[1] (minutes) in steps of lead_time_interval.
    lead_weights: {lead in minutes: integer repeat}, e.g. {120: 2} lists every +2h triple twice so that uniform
    sampling draws it twice as often (leads not listed: 1)
    min_sun_elev: None keeps every triple; else only triples whose three frames have a solar elevation of at least
    min_sun_elev degrees at the camera (daylight frames: the indexes keep about 05-19 UTC all year, dark in winter)
    """
    assert prev_offset >= lead_times[1], f"It_prev ({prev_offset} min before the target) must not be after I0 (lead {lead_times[1]} min)"

    triples = []
    for lead in range(lead_times[0], lead_times[1] + lead_time_interval, lead_time_interval):
        intersection = dataset.data.index.intersection(dataset.data.index - pd.Timedelta(prev_offset-lead, "min")).intersection(dataset.data.index - pd.Timedelta(prev_offset, "min"))
        end = dataset.data.loc[dataset.data.loc[intersection].index + pd.Timedelta(prev_offset, 'min')]["rowid"]
        start = dataset.data.loc[dataset.data.loc[intersection].index + pd.Timedelta(prev_offset-lead, 'min')]["rowid"]
        prev = dataset.data.loc[intersection]["rowid"]
        lead_triples = np.concatenate([prev.values[..., np.newaxis], start.values[..., np.newaxis], end.values[..., np.newaxis]], axis=1)
        repeat = int((lead_weights or {}).get(lead, 1))
        triples.extend([lead_triples] * repeat)
    
    idx_tuple = np.concatenate(triples)
    if min_sun_elev is not None:
        elev = solar_elevation(dataset.data.index, dataset.data["latitude"].iloc[0], dataset.data["longitude"].iloc[0])
        idx_tuple = idx_tuple[(elev[idx_tuple] >= min_sun_elev).all(axis=1)]
        if not len(idx_tuple):
            raise IndexError(f"no triple with all frames at a solar elevation >= {min_sun_elev} deg")

    dst = np.zeros((len(dataset.data)))
    sort_idx = np.lexsort([idx_tuple[:, 2], idx_tuple[:, 1], idx_tuple[:, 0]])
        
    return idx_tuple[sort_idx], dst

REF_AGE_SCALE_DAYS = 30.0  # the reference age channel holds age / 30 days (0 = taken just before I0), -1 = no reference


def reference_age_value(age_days):
    """Value of the reference age channel: age / REF_AGE_SCALE_DAYS, or -1 without a reference (age_days < 0 or NaN)"""
    age = np.asarray(age_days, dtype=np.float32)
    return np.where(np.isfinite(age) & (age >= 0), age / REF_AGE_SCALE_DAYS, -1.0).astype(np.float32)


def select_references(index, I0_times, target_times, max_age_days=14, tod_window_min=60, quantile=0.9,
                      min_sun_elev=5.0, min_age_days=0.0):
    """
    Clear-sky reference frame of every sample, from a camera's hourly clear-score index (clear_score_index.py):
    the latest clear frame strictly before I0 - min_age_days, at most max_age_days before I0, whose time of day is
    within tod_window_min minutes of the target's time of day (so it has roughly the target's light). min_age_days > 0
    keeps the reference from showing the current sky (ages are still counted from I0).
    A frame is clear when its clear_score is in the camera's top (1 - quantile) of daytime frames
    (sun_elev > min_sun_elev): a per-camera rank, so that hazy cameras also get references.

    Args:
        index: DataFrame of the camera index (columns time, path, valid, sun_elev, clear_score)
        I0_times, target_times: datetime64 arrays, one entry per sample
    Returns:
        ref (int array, -1 when no frame qualifies) into the returned candidate paths, age in days (NaN when none),
        candidate paths (bytes array), candidate times (datetime64 array)
    """
    day = index['valid'].astype(bool) & (index['sun_elev'] > min_sun_elev)
    score = index['clear_score'].where(day)
    threshold = np.nanquantile(score, quantile) if day.any() else np.inf
    cand = index[day & (score >= threshold) & (score > 0)]
    c_time = pd.to_datetime(cand['time']).to_numpy().astype('datetime64[ns]')
    c_hour = pd.DatetimeIndex(c_time).hour.to_numpy()
    c_paths = cand['path'].to_numpy(dtype=str).astype(np.bytes_)

    t0 = np.asarray(I0_times).astype('datetime64[ns]')
    tt = pd.DatetimeIndex(np.asarray(target_times).astype('datetime64[ns]'))
    tod = (tt.hour * 60 + tt.minute).to_numpy()
    earliest = t0 - np.timedelta64(int(max_age_days * 24 * 60), 'm')
    latest = t0 - np.timedelta64(int(round(min_age_days * 24 * 60)), 'm')  # candidates strictly before

    best = np.full(len(t0), -1, dtype=np.int64)
    best_time = np.full(len(t0), np.datetime64('NaT'), dtype='datetime64[ns]')
    # the index is hourly: for every hour of day, the latest candidate of that hour before each I0
    for h in range(24):
        sel = np.flatnonzero(c_hour == h)
        if len(sel) == 0:
            continue
        diff = np.abs(tod - h * 60)
        allowed = np.minimum(diff, 24 * 60 - diff) <= tod_window_min
        order = sel[np.argsort(c_time[sel])]
        times_h = c_time[order]
        k = np.searchsorted(times_h, latest, side='left') - 1  # strictly before I0 - min_age_days
        ok = allowed & (k >= 0)
        k = np.clip(k, 0, None)
        ok &= times_h[k] >= earliest
        newer = ok & (np.isnat(best_time) | (times_h[k] > best_time))
        best[newer] = order[k[newer]]
        best_time[newer] = times_h[k[newer]]

    age = np.where(best >= 0, (t0 - best_time) / np.timedelta64(1, 'D'), np.nan).astype(np.float32)
    return best, age, c_paths, c_time


REF_PREV24H = -2  # ref_idx of a sample whose reference is its It_prev frame (fallback "prev24h")


class PanoramaNorthRoll(v2.Transform):
    """Roll 360 deg panorama to North heading"""

    def __init__(self, heading, angle=360):
        self.heading = heading
        self.angle = angle
        super().__init__()

    def _transform(self, inpt, params):

        _, image_height, image_width = F.get_dimensions(inpt)
        half_px = int(image_width / 2)
        original_width = int(image_width * self.angle / 360)
        heading_horiz_px = int(self.heading * original_width)

        if isinstance(inpt, tv_tensors.Image):
            img = torch.roll(inpt, half_px - heading_horiz_px, dims=-1)
            img = v2.functional.to_image(img)
        elif type(inpt) == torch.Tensor:
            img = torch.roll(inpt, half_px - heading_horiz_px, dims=-1)
        elif isinstance(inpt, Img.Image):
            img = F.to_tensor(inpt)
            img = torch.roll(img, half_px - heading_horiz_px, dims=-1)
            img = F.to_pil_image(img)

        return img

class PanoramaExpand(v2.Transform):
    """Expand panorama to 360 field of view"""

    def __init__(self, angle):
        self.angle = angle
        super().__init__()

    def _transform(self, inpt, params):

        _, image_height, image_width = F.get_dimensions(inpt)
        new_width = int(360 * image_width / self.angle)

        if self.angle != 360:
            new_shape = list(inpt.shape)
            new_shape[-1] = new_width
            img = torch.zeros(new_shape, dtype=inpt.dtype, device=inpt.device)
            if isinstance(inpt, tv_tensors.Image):
                img[..., :image_width] = inpt
            elif isinstance(inpt, Img.Image):
                img[..., :image_width] = F.to_tensor(inpt)
                img = F.to_pil_image(img)
        else:
            img = inpt

        if isinstance(inpt, tv_tensors.Image):
            return v2.functional.to_image(img)
        
        return img
    
class PanoramaContract(v2.Transform):
    """Undo PanoramaExpand — crops back to the original field of view"""

    def __init__(self, angle):
        self.angle = angle
        super().__init__()

    def _transform(self, inpt, params):

        _, image_height, image_width = F.get_dimensions(inpt)
        original_width = int(image_width * self.angle / 360)

        if self.angle != 360:
            return F.crop(inpt, 0, 0, image_height, original_width)
        else:
            return inpt


class PanoramaRandomCrop(v2.Transform):
    """Crop panorama at random location"""

    def __init__(self, size):
        super().__init__()

        if isinstance(size, int):
            size = [size, size]
        elif (isinstance(size, list) or isinstance(size, tuple)) and len(size) in {1, 2}:
            if len(size) == 1:
                size = size + size
            else:
                size = list(size)
        else:
            raise ValueError(
                f"size can be an integer, or a sequence of one or two integers, but got {size} instead."
            )
        self.size = size
        self.crop_height, self.crop_width = size

    def _get_params(self, flat_inputs):
        horiz_px = (torch.rand(size=(1,))).item()
        params = dict(horiz_px=horiz_px)
        return params

    def _transform(self, inpt, params):

        _, image_height, image_width = F.get_dimensions(inpt)
        crop_height, crop_width = self.crop_height, self.crop_width
        crop_horiz_px = int(params["horiz_px"] * (image_width - crop_width))

        return F.crop(inpt, 0, crop_horiz_px, crop_height, crop_width)
    
class Photocast2DDataset(Dataset):
    """
    Photocast dataset wrapper (panorama images and 2D weather fields)
    """

    def __init__(self,
                 csv_file,
                 image_root_dir,
                 img_transform=None,
                 label=0):
        """
        Args:
            csv_file: Contains information on the timesteps available for training
            image_root_dir: root directory for panorama images
            label: class id returned with every sample (camera index for class-conditional training)
            weather_root_dir: root directory for 2D weather fields in netcdf format
            dem_file: an path to a netcdf file containing a DEM variable covering the area of interest
            weather_scaler_file: path to npz file containing mean and std for weather normalization
            viewshed_radius: radius in meters for cropping weather and DEM around camera location
            weighted_pairs: whether to weight training pairs based weighted sampling scheme
            w_transform: whether to apply normalization transform to weather data
            img_transform: torchvision transform to apply to images and corresponding masks
            lead_times: minimum and maximum lead times in minutes to include in training pairs
            reference_times: list of reference times for samples
        """
        self.data = pd.read_csv(csv_file, index_col=0)
        self.data.index = pd.to_datetime(self.data["reference"])

        # Netcdf file for 2024-12-29 broken TODO: exclude this somewhere else
        # self.data = self.data[self.data.index.date > pd.Timestamp("2025-01-01").date()]
        self.data["rowid"] = pd.RangeIndex(len(self.data))

        self.image_root_dir = image_root_dir
        self.label = label

        self.img_transform = img_transform
        self.tf_expand = PanoramaExpand(angle=self.data["angle"].iloc[0])
        self.tf_roll = PanoramaNorthRoll(angle=self.data["angle"].iloc[0], heading=self.data["north"].iloc[0])

    def __len__(self):
        return len(self.data)
     
    def __getitem__(self, index):

        if torch.is_tensor(index):
            index = index.tolist()

        # Load images: ref view, prev image(s), current image, target image
        I0 = F.to_image(Img.open(os.path.join(self.image_root_dir, self.data["path"].iloc[index])))

        # Expand panorama to 360 FOV
        _, H, W = F.get_dimensions(I0)
        I0 = self.tf_expand(I0)

        # Roll panorama to have North in center
        I0 = self.tf_roll(I0)

        if self.img_transform is not None:
            assert isinstance(I0, tv_tensors.Image)
            I0 = self.img_transform(I0)


        sample = {}
        sample["tensors"] = (I0,)
        sample["labels"] = self.label
        sample["view"] = self.data["cam"].iloc[0]

        return sample

class Photocast2DDatasetZarr(Dataset):
    """
    Photocast dataset wrapper (panorama images and 2D weather fields read from a shared zarr store).
    Each sample is an (It_prev, I0, It) triple with It_prev prev_offset (24h by default) before It and I0 lead_time
    before It.
    Adapted from photocast.dataloader.dataset.Photocast2DDatasetZarr without the holistic images.
    """

    def __init__(self,
                 csv_file,
                 image_root_dir,
                 shared_weather_ds,
                 weather_scaler_file,
                 weather_variables=None,
                 viewshed_radius=4000,
                 w_transform=True,
                 img_transform=None,
                 lead_times=[0, 360],
                 reference_times=[(-1, "D")],
                 date_ranges=None,
                 native_size=None,
                 reference=None,
                 minutes=None,
                 compact=False,
                 dem=None,
                 lead_time_interval=10,
                 lead_weights=None,
                 stale_i0=None,
                 prev_offset=1440,
                 min_sun_elev=None,
                 accum=None):
        """
        Args:
            csv_file: Contains information on the timesteps available for training
            image_root_dir: root directory for panorama images
            shared_weather_ds: xarray.Dataset with the spatial weather fields for the entire study domain
            weather_scaler_file: path to npz file containing mean and std for weather normalization
            viewshed_radius: radius in meters for cropping weather and DEM around camera location
            w_transform: whether to apply normalization transform to weather data
            img_transform: torchvision transform to apply to images and corresponding masks
            lead_times: minimum and maximum lead times in minutes to include in training triples
            reference_times: list of reference times for samples
            date_ranges: list of [start, end] datetimes (inclusive) of the images to keep, None keeps all
            native_size: None to expand every panorama to 360 deg and roll North to its center (the masks mark
                the padding); (H, multiple) to keep the camera's native field of view instead, resized to height H
                and a fixed width per camera (self.width, from its first image, rounded to a multiple of `multiple`
                such as the patch size). The angle_mask then holds the azimuth of every column (0 = North).
            reference: None for no reference frame, or a dict with the clear-sky reference settings
                (see select_references): dir (folder of the clear_score_index.py outputs), max_age_days,
                tod_window_min, quantile. Samples then also hold "reference": (Iref, ref_age), with Iref black and
                ref_age -1 when no clear frame qualifies (ref_age: age / REF_AGE_SCALE_DAYS, a [1] tensor).
                With reference.fallback "prev24h", samples without a clear frame use their It_prev frame (24h before
                the target) instead, with ref_age from its true age (I0 - It_prev) or reference.fallback_age when set
            minutes: None keeps every frame; a list of minutes past the hour to keep, e.g. [0] for hourly frames
                only (when the intra-hour images were not converted or were removed from image_root_dir)
            compact: native field of view only. Frames (I0, It, It_prev, Iref) stay uint8 in [0, 255] and the angle /
                view masks are a single row (C, 1, W), already in their final values; prepare_inputs turns a batch
                into the model inputs on the GPU. About 4x less data per sample and no float conversion in the
                data loader workers (the img_transform is skipped).
            dem: None, or the elevation (xarray.DataArray, metres, dims (y, x)) on the weather grid (open_dem). Its
                crop around the camera (the weather crop's bbox) is cut once, normalised (normalize_dem, NaN -> 0)
                and appended as the last channel of every normalised weather time step (w0, wt, wt_prev).
            lead_time_interval: step in minutes between the lead times of lead_times (60 for hourly frames)
            lead_weights: {lead in minutes: integer repeat} (see generate_training_three_tuples)
            stale_i0: None, or a dict {prob, max_hours} for training: with probability prob, the I0 image is replaced
                by the frame k hours earlier (k uniform in 1..max_hours, when that frame exists), while the weather w0,
                the lead time and every other input stay those of the true I0 time. The model then sees an I0 that
                lags the weather, as its own forecasts do in a rollout, and learns to draw the weather change that has
                not reached the image yet instead of persisting I0. Samples hold "i0_stale_h" (0 = real I0).
            prev_offset: minutes between It_prev and the target (1440: the same time of day the day before; 2880 for
                +24h models, whose I0 is the frame 24h before the target: It_prev is then the day before I0)
            min_sun_elev: None, or the minimum solar elevation in degrees of the three frames of a triple (daylight
                samples only)
            accum: None, or the accumulation channels (open_accum): {"store": running totals of snowfall, rainfall
                and potential melt (scripts/accum_to_zarr.py, accumulation.overnight_snow), "variables": e.g.
                ["snowfall", "rainfall", "melt"], "stats": {variable: (mean, std) of log1p(mm)}}. Every weather time
                step then gets len(variables) + 1 more channels, after the DEM: accumulation.accumulation_channels of
                the window since the previous frame of the sample (wt over (I0, It], w0 over (It_prev, I0], wt_prev
                over the 24h before It_prev), then its coverage (share of hours with KENDA fields). The hourly
                TOT_PREC_1H only covers the last hour of a step (1 of 24 hours for the +24h jump): this tells the
                model whether it snowed, rained or thawed in between.
        Samples also hold "lead": the lead time It - I0 in hours (a float32 scalar tensor).
        """
        self.data = pd.read_csv(csv_file, index_col=0)
        self.data.index = pd.to_datetime(self.data["reference"])

        if minutes is not None:
            self.data = self.data[np.isin(self.data.index.minute, list(minutes))]

        if date_ranges is not None:
            keep = np.zeros(len(self.data), dtype=bool)
            for start, end in date_ranges:
                keep |= (self.data.index >= pd.Timestamp(start)) & (self.data.index <= pd.Timestamp(end))
            self.data = self.data[keep]
        self.data["rowid"] = pd.RangeIndex(len(self.data))

        self.image_root_dir = image_root_dir

        # Weather crop settings
        self.viewshed_radius = viewshed_radius
        self.bbox = self.get_bbox(
            (self.data["latitude"].iloc[0], self.data["longitude"].iloc[0]),
            viewshed_radius
        )

        # weather columns to load from zarr dataset
        self.weather_columns = list(weather_variables) if weather_variables is not None else list(INCA_VARIABLES)
        self._weather_ds = shared_weather_ds[self.weather_columns]

        # load scaler file for weather normalization
        weather_std_file = np.load(weather_scaler_file)
        weather_std = []
        missing = [c for c in self.weather_columns if c not in weather_std_file]
        assert not missing, "weather variables {} not in {}".format(missing, weather_scaler_file)
        for c in self.weather_columns:
            weather_std.append(weather_std_file[c])

        weather_std.append([0, 366]) # scaling for doy
        weather_std.append([0, 24 * 60]) # scaling for tod in minutes

        self.std_scaler = np.stack(weather_std, axis=0)

        # Static elevation crop of the camera, (1, H_w, W_w), cut once
        self.dem_crop = self.get_dem_crop(dem) if dem is not None else None

        # Running accumulation totals on the cells of the weather crop (read lazily, 4 hours per sample)
        self.accum = accum
        if accum is not None:
            self.set_accum_crop(accum)

        self.img_transform = img_transform
        self.tf_expand = PanoramaExpand(angle=self.data["angle"].iloc[0])
        self.tf_roll = PanoramaNorthRoll(angle=self.data["angle"].iloc[0], heading=self.data["north"].iloc[0])
        self.w_transform = w_transform

        # Generate index
        self.pairs, self.dst = generate_training_three_tuples(self, lead_times=lead_times, reference_times=reference_times,
                                                              lead_time_interval=lead_time_interval, lead_weights=lead_weights,
                                                              prev_offset=prev_offset, min_sun_elev=min_sun_elev)
        self.prev_offset = prev_offset
        self.stale_i0 = stale_i0

        # Native field of view: one width per camera, so that every frame of the camera has the same size
        self.native_size = native_size
        self.width = None
        if native_size is not None:
            height, multiple = native_size
            with Img.open(os.path.join(self.image_root_dir, self.data["path"].iloc[0])) as img:
                w, h = img.size
            self.width = max(multiple, int(round(w * height / h / multiple)) * multiple)
            self.angle = float(self.data["angle"].iloc[0])
            self.north = float(self.data["north"].iloc[0])

        # Per-image fields read in __getitem__, as plain numpy arrays: indexing the object (string) columns of
        # self.data from forked dataloader workers touches Python refcounts, which copies the DataFrame pages into
        # every worker over time (host memory grows until the job is OOM killed)
        self.paths = self.data["path"].to_numpy(dtype=str).astype(np.bytes_)  # fixed-width bytes, 1 byte per character
        self.times = self.data.index.to_numpy()
        self.cam = str(self.data["cam"].iloc[0])
        # frame lookup by time (stale I0): sorted times and their rows
        self.time_order = np.argsort(self.times, kind="stable")
        self.sorted_times = self.times[self.time_order]

        # Clear-sky reference frame of every sample (index into self.ref_paths, -1 for none)
        assert not compact or native_size is not None, "compact samples are for native field of view data only"
        self.compact = compact
        self.reference = reference
        if reference is not None:
            camera = os.path.splitext(os.path.basename(csv_file))[0]
            index_csv = os.path.join(reference["dir"], f"{camera}.csv")
            if os.path.exists(index_csv):
                index = pd.read_csv(index_csv, usecols=["time", "path", "valid", "sun_elev", "clear_score"])
            else:
                print(f"WARNING: no clear-score index for {camera} ({index_csv}): no reference frames")
                index = pd.DataFrame({"time": pd.Series(dtype=str), "path": pd.Series(dtype=str),
                                      "valid": pd.Series(dtype=bool), "sun_elev": pd.Series(dtype=float),
                                      "clear_score": pd.Series(dtype=float)})
            ref, age, self.ref_paths, self.ref_times = select_references(
                index, self.times[self.pairs[:, 1]], self.times[self.pairs[:, 2]],
                max_age_days=reference.get("max_age_days", 14), tod_window_min=reference.get("tod_window_min", 60),
                quantile=reference.get("quantile", 0.9), min_age_days=reference.get("min_age_days", 0.0))
            self.ref_age = reference_age_value(age)
            self.clear_fraction = float((ref >= 0).mean()) if len(ref) else 0.0
            # fallback: the sample's It_prev frame (24h before the target) when no clear frame qualifies
            fallback = reference.get("fallback", "none")
            assert fallback in ("none", "prev24h"), f"unknown reference.fallback {fallback!r}"
            if fallback == "prev24h":
                use = ref < 0
                ref[use] = REF_PREV24H
                if reference.get("fallback_age") is not None:
                    self.ref_age[use] = reference["fallback_age"]
                else:
                    prev_age = (self.times[self.pairs[:, 1]] - self.times[self.pairs[:, 0]]) / np.timedelta64(1, "D")
                    self.ref_age[use] = reference_age_value(prev_age[use])
            self.ref_idx = ref.astype(np.int32)
            self.ref_fraction = float((ref != -1).mean()) if len(ref) else 0.0

    def __len__(self):
        return len(self.pairs)

    def get_bbox(self, gps_coords, radius):
        """Get bounding box approximating camera viewshed

        Args:
            gps_coords (tuple): GPS latitude-longitude pair
            radius (float): viewshed radius
        """

        coords = get_local_coordinates(np.array(gps_coords)[None])
        bbox = [coords[:, 0].item() - radius,
                coords[:, 1].item() - radius,
                coords[:, 0].item() + radius,
                coords[:, 1].item() + radius]
        return bbox

    def get_dem_crop(self, dem):
        """Normalised DEM crop (1, H_w, W_w) on the same cells as the weather crop (get_weather_crop)

        Args:
            dem (xarray.DataArray): elevation in metres with dims (y, x) on the weather grid (open_dem)
        """

        crop = dem.sel(x=slice(self.bbox[0], self.bbox[2]), y=slice(self.bbox[1], self.bbox[3]))
        grid = self._weather_ds.sel(x=slice(self.bbox[0], self.bbox[2]), y=slice(self.bbox[1], self.bbox[3]))
        assert np.array_equal(crop.x.values, grid.x.values) and np.array_equal(crop.y.values, grid.y.values), \
            "the DEM grid does not match the weather grid around bbox {}: regrid it (scripts/dem_to_zarr.py)".format(self.bbox)
        values = crop.transpose("y", "x").values.astype(np.float32)

        # Invert y-axis to have N pointing up (as the weather); cells without elevation (outside the DEM) -> 0 m
        dem = torch.flip(torch.from_numpy(values), dims=(0,))
        return normalize_dem(dem).nan_to_num(0.0)[None]

    def set_accum_crop(self, accum):
        """Lazy crop of the running accumulation totals (accum["store"], scripts/accum_to_zarr.py) on the cells of the
        weather crop, and the valid-hour counts (HOURS_CUM, in memory)"""
        store = accum["store"]
        self.accum_read = sorted({s for v in accum["variables"] for s in
                                  (("snowfall", "rainfall") if v == "precip" else (v,))})
        crop = store[[cum_name(v) for v in self.accum_read]].sel(
            x=slice(self.bbox[0], self.bbox[2]), y=slice(self.bbox[1], self.bbox[3]))
        grid = self._weather_ds.sel(x=slice(self.bbox[0], self.bbox[2]), y=slice(self.bbox[1], self.bbox[3]))
        assert np.array_equal(crop.x.values, grid.x.values) and np.array_equal(crop.y.values, grid.y.values), \
            "the accumulation store is not on the weather grid around bbox {} (scripts/accum_to_zarr.py)".format(self.bbox)
        self.accum_crop = crop.transpose("datetime", "y", "x")
        self.accum_times = pd.DatetimeIndex(store["datetime"].values)
        self.accum_hours = accum["hours"]

    def accum_totals(self, dt):
        """Running totals at the hour dt: {variable: (H_w, W_w) mm, "hours": valid hours}; 0 before the store starts"""
        i = self.accum_times.get_loc(dt) if dt >= self.accum_times[0] else None
        shape = (self.accum_crop.sizes["y"], self.accum_crop.sizes["x"])
        tot = {v: (np.zeros(shape, dtype=np.float32) if i is None else self.accum_crop[cum_name(v)].isel(datetime=i).values)
               for v in self.accum_read}
        if "precip" in self.accum["variables"]:
            tot["precip"] = tot["snowfall"] + tot["rainfall"]
        tot["hours"] = 0 if i is None else int(self.accum_hours[i])
        return tot

    def accum_channels(self, start, end, totals):
        """accumulation.accumulation_channels of the window (start, end] from the running totals ({time: totals}),
        (len(variables) + 1, H_w, W_w) with N up"""
        n = int((end - start) / pd.Timedelta(1, "h"))
        ch = channels_from_totals(totals[start], totals[end], n, self.accum["variables"], self.accum["stats"])
        return torch.flip(torch.from_numpy(ch), dims=(1,))

    def stale_frame(self, I0_idx):
        """(row of the image used as I0, its age in hours): with probability stale_i0.prob the frame k hours before
        I0 (k uniform in 1..max_hours) when it exists, else I0 itself (age 0)"""
        if not self.stale_i0 or torch.rand(()).item() >= self.stale_i0.get("prob", 0.0):
            return I0_idx, 0
        k = int(torch.randint(1, int(self.stale_i0.get("max_hours", 2)) + 1, ()).item())
        t = self.times[I0_idx] - np.timedelta64(k, "h")
        j = int(np.searchsorted(self.sorted_times, t))
        if j < len(self.sorted_times) and self.sorted_times[j] == t:
            return int(self.time_order[j]), k
        return I0_idx, 0

    def prepare_weather(self, w):
        """Model input of a raw weather crop (get_weather_crop): normalised (with the NaN mask channel), then the
        DEM channel when the dataset has one"""
        if self.w_transform:
            w = normalize_weather(w, self.std_scaler)
        if self.dem_crop is not None:
            w = torch.cat([w, self.dem_crop], dim=0)
        return w

    def get_weather_crop(self, dt):
        """Get weather crop based on viewshed radius

        Args:
            dt (pd.Timestamp): datetime of the image
        """

        wt = self._weather_ds.sel(
            datetime=dt.strftime(format="%Y-%m-%dT%H:%M:%S"),
            x=slice(self.bbox[0], self.bbox[2]),
            y=slice(self.bbox[1], self.bbox[3]),
            ).to_array().values

        # Add time to weather vector
        doy = dt.dayofyear
        minutes = (dt - pd.to_datetime(dt.date())).total_seconds() / 60
        time = np.array([doy, minutes])
        time = np.broadcast_to(time[:, np.newaxis, np.newaxis], (2, wt.shape[1], wt.shape[2]))

        wt = np.concatenate([wt, time])

        # Invert y-axis to have N pointing up
        wt = torch.flip(torch.Tensor(wt), dims=(1,))

        return wt

    def __getitem__(self, index):

        if torch.is_tensor(index):
            index = index.tolist()

        It_prev_idx, I0_idx, It_idx = self.pairs[index]

        # Stale I0 (training augmentation): the image of an earlier frame, everything else at the true I0 time.
        # torch RNG: seeded per data loader worker (numpy is not)
        I0_img_idx, stale_h = self.stale_frame(I0_idx)

        # Load images: prev image (prev_offset before the target, 24h by default), current image, target image
        It_prev = F.to_image(Img.open(os.path.join(self.image_root_dir, self.paths[It_prev_idx].decode())))
        I0 = F.to_image(Img.open(os.path.join(self.image_root_dir, self.paths[I0_img_idx].decode())))
        It = F.to_image(Img.open(os.path.join(self.image_root_dir, self.paths[It_idx].decode())))

        # Clear-sky reference frame, black (-1 after normalization) when none qualifies
        Iref, ref_time = None, ""
        if self.reference is not None:
            r = int(self.ref_idx[index])
            if r == REF_PREV24H:
                Iref = tv_tensors.Image(It_prev.clone())
                ref_time = pd.Timestamp(self.times[It_prev_idx]).strftime('%Y-%m-%d_%H:%M') + " (It_prev)"
            elif r >= 0:
                try:
                    Iref = F.to_image(Img.open(os.path.join(self.image_root_dir, self.ref_paths[r].decode())).convert("RGB"))
                    ref_time = pd.Timestamp(self.ref_times[r]).strftime('%Y-%m-%d_%H:%M')
                except OSError:
                    Iref = None
            ref_age = torch.tensor([self.ref_age[index] if Iref is not None else -1.0], dtype=torch.float32)
            if Iref is None:
                Iref = tv_tensors.Image(torch.zeros_like(I0))
            elif Iref.shape[-2:] != I0.shape[-2:]:
                # the camera resolution can change over time
                Iref = F.resize(Iref, list(I0.shape[-2:]), interpolation=v2.InterpolationMode.BICUBIC, antialias=True)
        frames = (I0, It, It_prev) if Iref is None else (I0, It, It_prev, Iref)

        # Crop corresponding 2D weather maps
        times = [pd.Timestamp(self.times[i]) for i in (It_prev_idx, I0_idx, It_idx)]
        wt_prev = self.get_weather_crop(times[0])
        w0 = self.get_weather_crop(times[1])
        wt = self.get_weather_crop(times[2])

        if self.native_size is not None:
            # Native field of view, resized to the camera's fixed size: no padding, so the view mask is all ones
            H, W = self.native_size[0], self.width
            frames = tuple(F.resize(I, [H, W], interpolation=v2.InterpolationMode.BICUBIC, antialias=True)
                           for I in frames)
            # azimuth of every column: the image spans `angle` degrees, North at column north * W
            azimuth = (torch.arange(W) - self.north * W) * (self.angle / 360.0) * (2 * torch.pi / W)
            if self.compact:
                # one row, final values (what img_transform makes of the full masks): [cos, sin, 0], and the view
                # mask through the same grayscale conversion (0.9999)
                angle_mask = torch.stack([torch.cos(azimuth), torch.sin(azimuth), torch.zeros(W)])[:, None, :]
                view_mask = F.rgb_to_grayscale(torch.ones((3, 1, W)))
            else:
                view_mask = F.to_image(torch.ones((1, H, W)))
                cos = torch.cos(azimuth).unsqueeze(0).expand(H, -1)
                sin = torch.sin(azimuth).unsqueeze(0).expand(H, -1)
                angle_mask = F.to_image((torch.stack([cos, sin, torch.zeros_like(sin)], dim=0) + 1.0) / 2.0)
        else:
            # Expand panorama to 360 FOV, keeping track of the expanded region with a mask image
            _, H, W = F.get_dimensions(I0)
            view_mask = F.to_image(torch.ones((1, H, W)))
            *frames, view_mask = self.tf_expand(*frames, view_mask)

            # Roll panorama to have North in center
            *frames, view_mask = self.tf_roll(*frames, view_mask)
            frames = tuple(frames)

            # Encode the heading as cos(theta) and sin(theta) frames matching image dimensions,
            # so the mapping between panorama and weather heading can be learned
            _, H, W = F.get_dimensions(frames[0])
            cos = torch.cos(torch.linspace(0, 2 * torch.pi, W).unsqueeze(0).expand(H, -1))
            sin = torch.sin(torch.linspace(0, 2 * torch.pi, W).unsqueeze(0).expand(H, -1))
            angle_mask = torch.stack([cos, sin, torch.zeros_like(sin)], dim=0)
            angle_mask = (angle_mask + 1.0) / 2.0
            # Assuming North centered images, roll angle mask to have 0 at half-width
            angle_mask = F.to_image(torch.roll(angle_mask, int(W / 2)))

        if self.img_transform is not None and not self.compact:
            assert all(isinstance(I, tv_tensors.Image) for I in (*frames, view_mask, angle_mask))
            # one call, so random crops are the same for every frame and mask
            *frames, view_mask, angle_mask = self.img_transform(*frames, view_mask, angle_mask)
            # Drop redundant dimensions
            view_mask = F.rgb_to_grayscale(view_mask)

        I0, It, It_prev = frames[:3]

        w0, wt, wt_prev = (self.prepare_weather(w) for w in (w0, wt, wt_prev))
        if self.accum is not None:
            # snowfall / rainfall / melt since the previous frame of the sample, then coverage (the last channels)
            t_prev, t0, t = times
            windows = [(t_prev - pd.Timedelta(1, "D"), t_prev), (min(t_prev, t0), t0), (min(t0, t), t)]
            totals = {dt: self.accum_totals(dt) for dt in {d for w in windows for d in w}}
            wt_prev, w0, wt = (torch.cat([w, self.accum_channels(a, b, totals)], dim=0)
                               for w, (a, b) in zip((wt_prev, w0, wt), windows))

        sample = {}
        sample["tensors"] = (I0, It, It_prev, w0, wt, wt_prev, angle_mask, view_mask)
        sample["view"] = self.cam
        sample["datetimes"] = [dt.strftime('%Y-%m-%d_%H:%M') for dt in times]
        sample["lead"] = torch.tensor((times[2] - times[1]) / pd.Timedelta(1, "h"), dtype=torch.float32)
        sample["i0_stale_h"] = stale_h
        if self.reference is not None:
            sample["reference"] = (frames[3], ref_age)
            sample["reference_time"] = ref_time

        return sample

def get_photocast_transforms(cfg, crop="center"):
    """
    Image transforms shared by training and evaluation (output in [-1, 1]).
    crop: "center" for a fixed crop at the panorama center, i.e. the North-facing view after PanoramaNorthRoll,
    "random" for a crop at a random heading (same crop for all frames and masks of a sample),
    "panorama" to resize the full 360 deg panorama to exactly img_size, e.g. (256, 2048), so every column
    maps to the same heading for every camera,
    "native" to keep the camera's native field of view at its own width (the dataset resizes it, see native_size),
    None to keep the full panorama (resized to the crop height, aspect preserved)
    """

    if crop == "native":
        crop = None  # the dataset resizes to (H, camera width) itself: only the height resize below (a no-op) applies
    if crop == "panorama":
        return v2.Compose([
            v2.Resize(tuple(cfg['data']['img_size']), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])

    crops = {
        "center": v2.CenterCrop(cfg['data']['img_size']),
        "random": PanoramaRandomCrop(cfg['data']['img_size']),
        None: v2.Identity(),
    }
    return v2.Compose([
        v2.Resize(cfg['data']['img_size'][0], interpolation=v2.InterpolationMode.BICUBIC),
        crops[crop],
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

def native_size_from_cfg(cfg):
    """(height, width multiple) of native field of view panoramas"""
    return (cfg['data']['img_size'][0], cfg['data'].get('width_multiple', 32))

def reference_from_cfg(cfg):
    """Clear-sky reference settings (data.reference in the config), None when absent or not enabled"""
    reference = cfg["data"].get("reference")
    if not reference or not reference.get("enabled", True):
        return None
    return reference

# weather variables of the INCA zarr, used when data.weather_variables is not set (configs of older runs)
INCA_VARIABLES = ('FF', 'PT', 'WG', 'CT', 'RS', 'Z0', 'TW', 'TD', 'TG', 'ZS', 'RR', 'SU', 'ZM', 'DD', 'TT')


def open_weather(cfg):
    """Weather zarr store data.weather_root_dir/data.weather_zarr (default inca.zarr), opened once and shared"""
    path = os.path.join(cfg["data"]["weather_root_dir"], cfg["data"].get("weather_zarr", "inca.zarr"))
    return xr.open_zarr(path, consolidated=True, chunks=None)


def weather_variables_from_cfg(cfg):
    return cfg["data"].get("weather_variables") or list(INCA_VARIABLES)


def stale_i0_from_cfg(cfg):
    """Stale-I0 augmentation settings (data.stale_i0 in the config, training only), None when absent or not enabled"""
    stale = cfg["data"].get("stale_i0")
    if not stale or not stale.get("enabled", True) or stale.get("prob", 0.0) <= 0:
        return None
    return stale


def triple_kwargs_from_cfg(cfg):
    """Dataset arguments of the sample triples from the config: data.prev_offset (minutes between It_prev and the
    target, 1440 when absent) and data.min_sun_elev (daylight filter in degrees, None when absent)"""
    return dict(prev_offset=int(cfg["data"].get("prev_offset", 1440)), min_sun_elev=cfg["data"].get("min_sun_elev"))


def dem_from_cfg(cfg):
    """DEM settings (data.dem in the config), None when absent or not enabled"""
    dem = cfg["data"].get("dem")
    if not dem or not dem.get("enabled", True):
        return None
    return dem


def open_dem(cfg, required=False):
    """
    Elevation (xarray.DataArray in metres, dims (y, x), on the weather grid) from the zarr store data.dem.path
    (made by scripts/dem_to_zarr.py), loaded into memory once and shared by every camera; None when data.dem is not
    enabled. required: the model was trained with the DEM, so it must be configured.
    """
    dem = dem_from_cfg(cfg)
    if dem is None:
        assert not required, "the model takes the DEM as a weather channel: enable data.dem in the config"
        return None
    return xr.open_zarr(dem["path"], consolidated=True)["DEM"].load()


ACCUM_DEFAULT_VARIABLES = ["snowfall", "rainfall", "melt"]


def accum_from_cfg(cfg):
    """Accumulation channel settings (data.accumulation in the config), None when absent or not enabled"""
    acc = cfg["data"].get("accumulation")
    if not acc or not acc.get("enabled", True):
        return None
    return acc


def accum_oversample_from_cfg(cfg):
    """Oversampling of the snowfall / snowmelt samples (data.accum_oversample in the config), None when absent or off"""
    o = cfg["data"].get("accum_oversample")
    if not o or not o.get("enabled", True):
        return None
    return o


def accum_sample_weights(datasets, cameras, oversample):
    """
    Sampling weight of every sample (concatenated in dataset order, as the ConcatDataset): oversample["factor"] for the
    samples whose window I0 -> target has, in the camera's weather crop, snowfall >= snowfall_mm or realised snowmelt
    >= melt_mm, 1 for the others. From the crop-mean series of scripts/accum_camera_series.py (oversample["series"]):
    running totals of snowfall and a snowpack proxy swe (a bucket filled by snowfall and emptied by potential melt),
    so the realised melt over (a, b] is swe[a] + snowfall(a, b] - swe[b] (the potential melt alone is large on any
    warm night). Samples outside the series (before the store starts) count as no event.
    Returns the weights (float32) and the per-sample (snowfall, melt) event flags.
    """
    z = np.load(oversample["series"])
    index = {str(c): k for k, c in enumerate(z["cameras"])}
    times = pd.DatetimeIndex(z["times"])
    snowfall, swe = z["snowfall"], z["swe"]
    snow_mm, melt_mm = oversample.get("snowfall_mm", 2.0), oversample.get("melt_mm", 2.0)
    factor = float(oversample.get("factor", 4.0))
    assert factor >= 1, "accum_oversample.factor must be >= 1"
    snow_ev, melt_ev = [], []
    for cam, d in zip(cameras, datasets):
        k = index.get(cam)
        if k is None:
            print(f"WARNING: {cam} not in {oversample['series']} (scripts/accum_camera_series.py): no oversampling")
            snow_ev.append(np.zeros(len(d), dtype=bool)); melt_ev.append(np.zeros(len(d), dtype=bool))
            continue
        ia = times.get_indexer(pd.DatetimeIndex(d.times[d.pairs[:, 1]]))
        ib = times.get_indexer(pd.DatetimeIndex(d.times[d.pairs[:, 2]]))
        ok = (ia >= 0) & (ib >= 0)
        ia, ib = np.where(ok, ia, 0), np.where(ok, ib, 0)
        snow = snowfall[k, ib].astype(np.float64) - snowfall[k, ia]
        melt = swe[k, ia].astype(np.float64) + snow - swe[k, ib]
        snow_ev.append(ok & (snow >= snow_mm)); melt_ev.append(ok & (melt >= melt_mm))
    snow_ev, melt_ev = np.concatenate(snow_ev), np.concatenate(melt_ev)
    weights = np.where(snow_ev | melt_ev, factor, 1.0).astype(np.float32)
    return weights, (snow_ev, melt_ev)


def load_accum_stats(path, variables):
    """{variable: (mean, std) of log1p(mm)} from the npz of scripts/accum_stats.py"""
    f = np.load(path)
    missing = [v for v in variables if v not in f]
    assert not missing, "accumulation variables {} not in {} (scripts/accum_stats.py)".format(missing, path)
    return {v: (float(f[v][0]), float(f[v][1])) for v in variables}


def open_accum(cfg, required=False, recorded=None):
    """
    Accumulation channels (data.accumulation in the config) for Photocast2DDatasetZarr(accum=...): {"store": the
    running totals of scripts/accum_to_zarr.py, opened lazily and shared by every camera, "hours": its valid-hour
    counts, "variables", "stats", "phase_temperature"}; None when data.accumulation is not enabled.
    required: the model was trained with them, so they must be configured. recorded: the settings a checkpoint was
    trained with (train_args.accum: variables and stats), used instead of the config's so evaluation matches training;
    the config then only gives the store's path (data.accumulation.path, whether enabled or not).
    """
    # a checkpoint's recorded settings only need the store's path (enabled or not)
    acc = accum_from_cfg(cfg) if recorded is None else cfg["data"].get("accumulation")
    if acc is None:
        assert not required, "the model takes accumulation weather channels: set data.accumulation in the config"
        return None
    store = xr.open_zarr(acc["path"], consolidated=True, chunks=None)
    phase = (recorded or acc).get("phase_temperature", "wet_bulb")
    assert store.attrs.get("phase_temperature") == phase, "{} was built with phase temperature {}, not {}".format(
        acc["path"], store.attrs.get("phase_temperature"), phase)
    if recorded is not None:
        variables, stats = list(recorded["variables"]), {v: tuple(recorded["stats"][v]) for v in recorded["variables"]}
    else:
        variables = list(acc.get("variables") or ACCUM_DEFAULT_VARIABLES)
        # None until scripts/accum_stats.py has written the file (training then stops with a message)
        stats = load_accum_stats(acc["stats"], variables) if acc.get("stats") and os.path.exists(acc["stats"]) else None
    return dict(store=store, hours=store["HOURS_CUM"].values, variables=variables, stats=stats, phase_temperature=phase,
                path=acc["path"])


def accum_record(accum):
    """What a checkpoint records of its accumulation channels (train_args.accum), None without them"""
    if accum is None:
        return None
    return dict(variables=list(accum["variables"]), stats={v: list(accum["stats"][v]) for v in accum["variables"]},
                phase_temperature=accum["phase_temperature"])

CAMERA_CSV_DIRS = ("2026-11-25_train_cams", "2026-11-25_test_cams")  # searched in order (test: held-out cameras)

def camera_csv_path(cfg, camera):
    for folder in CAMERA_CSV_DIRS:
        path = os.path.join(cfg['data']['image_root_dir'], "images", folder, f"{camera}.csv")
        if os.path.exists(path):
            return path
    return os.path.join(cfg['data']['image_root_dir'], "images", CAMERA_CSV_DIRS[0], f"{camera}.csv")

def frames_to_float(x):
    """uint8 frames of compact samples in [0, 255] -> float in [-1, 1] (as ToDtype + Normalize); floats unchanged"""
    return x.float() / 127.5 - 1.0 if x.dtype == torch.uint8 else x


def prepare_inputs(tensors):
    """
    Model inputs from a batch of (I0, It, It_prev, w0, wt, wt_prev, angle_mask, view_mask[, Iref, ref_age]), on the
    device: uint8 frames of compact samples to [-1, 1], single-row masks (N, C, 1, W) expanded to the frame height.
    Batches of regular (float, full-size) samples pass through unchanged.
    """
    tensors = [frames_to_float(t) for t in tensors]
    H = tensors[0].shape[-2]
    for k in (6, 7):  # angle_mask, view_mask
        if tensors[k].shape[-2] == 1 and H > 1:
            tensors[k] = tensors[k].expand(-1, -1, H, -1)
    return tensors


def get_photocast_dataloader(cfg):
    """
    Training dataset over all cameras in cfg["data"]["train"], with the weather zarr store (and the DEM, data.dem)
    opened once and shared by every camera. Samples are dicts with
    "tensors": (I0, It, It_prev, w0, wt, wt_prev, angle_mask, view_mask), and with data.reference enabled
    "reference": (Iref, ref_age).
    With train_crop "native", every camera has its own width and dataset.widths holds the width of every sample
    (batch them with util.sampler.WidthBinBatchSampler).
    """

    # "random": img_size crops at a random heading; "panorama": full panoramas resized to img_size;
    # "native": native field of view at a per-camera width (multiple of data.width_multiple, the patch size)
    train_crop = cfg["data"].get("train_crop", "random")
    transforms = get_photocast_transforms(cfg, crop=train_crop)
    native_size = native_size_from_cfg(cfg) if train_crop == "native" else None

    reference = reference_from_cfg(cfg)

    shared_weather = open_weather(cfg)
    dem = open_dem(cfg)
    accum = open_accum(cfg)
    assert accum is None or accum["stats"] is not None, \
        "data.accumulation needs its stats: run scripts/accum_stats.py and set data.accumulation.stats"

    datasets = []
    cameras = []

    for camera in tqdm(cfg["data"]["train"], "Loading training data"):

        try:
            datasets.append(
                Photocast2DDatasetZarr(csv_file=camera_csv_path(cfg, camera),
                                       image_root_dir=cfg['data']["image_root_dir"],
                                       shared_weather_ds=shared_weather,
                                       weather_scaler_file=cfg["data"]["weather_scaler_file"],
                                       weather_variables=weather_variables_from_cfg(cfg),
                                       viewshed_radius=cfg["data"]["viewshed_radius"],
                                       img_transform=transforms,
                                       lead_times=cfg["data"]["lead_times"],
                                       date_ranges=cfg["data"].get("date_ranges"),
                                       minutes=cfg["data"].get("minutes"),
                                       native_size=native_size,
                                       reference=reference,
                                       compact=native_size is not None and cfg["data"].get("compact_samples", True),
                                       dem=dem,
                                       lead_time_interval=cfg["data"].get("lead_time_interval", 10),
                                       lead_weights=cfg["data"].get("lead_weights"),
                                       stale_i0=stale_i0_from_cfg(cfg),
                                       accum=accum,
                                       **triple_kwargs_from_cfg(cfg))
            )
            cameras.append(camera)
        except IndexError as e:
            print(f"Error loading dataset for camera {camera}: {e}")
            continue

    dataset = torch.utils.data.ConcatDataset(datasets)
    dataset.cameras = cameras
    dataset.use_dem = dem is not None
    dataset.accum = accum_record(accum)
    dataset.widths = np.concatenate([np.full(len(d), d.width) for d in datasets]) if native_size is not None else None
    print(f"Loaded {len(cameras)}/{len(cfg['data']['train'])} cameras, {len(dataset)} samples")
    # sampling weights (util.sampler): oversampling of the snowfall / snowmelt samples, None = uniform
    dataset.sample_weights = None
    oversample = accum_oversample_from_cfg(cfg)
    if oversample is not None:
        dataset.sample_weights, (snow_ev, melt_ev) = accum_sample_weights(datasets, cameras, oversample)
        event = snow_ev | melt_ev
        share = dataset.sample_weights[event].sum() / max(dataset.sample_weights.sum(), 1)
        print(f"Oversampling x{oversample.get('factor', 4.0):g} of the samples with snowfall >= "
              f"{oversample.get('snowfall_mm', 2.0):g} mm or snowmelt >= {oversample.get('melt_mm', 2.0):g} mm between I0 "
              f"and the target ({oversample['series']}): {100 * snow_ev.mean():.1f}% snowfall, {100 * melt_ev.mean():.1f}% "
              f"snowmelt, {100 * event.mean():.1f}% either -> {100 * share:.1f}% of the draws")
    if dem is not None:
        print(f"DEM from {dem_from_cfg(cfg)['path']}: one extra weather channel per time step")
    if accum is not None:
        print(f"Accumulation from {accum['path']}: {len(accum['variables']) + 1} extra weather channels per time step "
              f"({', '.join(accum['variables'])} since the previous frame, coverage; {accum['phase_temperature']} phase)")
    leads = np.concatenate([(d.times[d.pairs[:, 2]] - d.times[d.pairs[:, 1]]) / np.timedelta64(1, "m") for d in datasets])
    values, counts = np.unique(leads, return_counts=True)
    print("Lead times: " + ", ".join(f"+{v / 60:g}h {100 * c / max(len(leads), 1):.0f}%" for v, c in zip(values, counts)))
    triple = triple_kwargs_from_cfg(cfg)
    print(f"It_prev {triple['prev_offset'] / 60:g}h before the target"
          + (f", daylight frames only (sun >= {triple['min_sun_elev']} deg)" if triple["min_sun_elev"] is not None else ""))
    stale = stale_i0_from_cfg(cfg)
    if stale is not None:
        print(f"Stale I0: with probability {stale['prob']}, I0 replaced by the frame 1-{stale.get('max_hours', 2)}h earlier")
    for camera, d in zip(cameras, datasets):
        print(f"  {camera}  {len(d)} samples ({len(d.data)} images)" + (f", width {d.width}" if d.width else "")
              + (f", reference for {100 * d.ref_fraction:.0f}% (clear frame {100 * d.clear_fraction:.0f}%)"
                 if reference is not None else ""))
    if reference is not None:
        n_ref = sum(d.ref_fraction * len(d) for d in datasets)
        n_clear = sum(d.clear_fraction * len(d) for d in datasets)
        print(f"Reference frames for {100 * n_ref / max(len(dataset), 1):.1f}% of the samples: clear frames for "
              f"{100 * n_clear / max(len(dataset), 1):.1f}% (max age {reference.get('max_age_days', 14)} days, "
              f"+-{reference.get('tod_window_min', 60)} min), It_prev fallback for {100 * (n_ref - n_clear) / max(len(dataset), 1):.1f}%")

    return dataset
