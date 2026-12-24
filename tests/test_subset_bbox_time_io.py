import numpy as np
import pytest
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

from clisops.core.subset import subset_bbox


@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize("selection", ["range", "values"])
def test_curvilinear_mask_only_reads_requested_dates(as_dataset, selection):
    data = np.arange(48, dtype=np.float32).reshape(4, 3, 4)
    times = np.asarray(xr.date_range("2001-01-01", periods=4, freq="D", calendar="noleap", use_cftime=True))
    read_times = []

    class TrackedArray(BackendArray):
        shape = data.shape
        dtype = data.dtype

        def __getitem__(self, key):
            def read(indices):
                read_times.extend(np.atleast_1d(np.arange(len(times))[indices[0]]))
                return data[indices]

            return indexing.explicit_indexing_adapter(key, self.shape, indexing.IndexingSupport.OUTER_1VECTOR, read)

    lon = np.array([[-3, -2, -1, 0], [-2, -1, 0, 1], [-1, 0, 1, 2]])
    lat = np.array([[39, 40, 41, 42], [40, 41, 42, 43], [41, 42, 43, 44]])
    coords = {
        "time": times,
        "y": [0, 1, 2],
        "x": [0, 1, 2, 3],
        "lon": (("y", "x"), lon),
        "lat": (("y", "x"), lat),
    }
    dims = ("time", "y", "x")
    source = xr.Dataset({"ice": xr.Variable(dims, indexing.LazilyIndexedArray(TrackedArray()))}, coords=coords)
    source["time_quality"] = ("time", [10, 11, 12, 13])
    if not as_dataset:
        source = source.ice
    if selection == "range":
        keep = [1, 2]
        opts = {"start_date": "2001-01-02", "end_date": "2001-01-03"}
    else:
        keep = [0, 3]
        opts = {"time_values": ["2001-01-01", "2001-01-04"]}

    result = subset_bbox(source, lon_bnds=(-1, 1), lat_bnds=(40, 43), **opts)
    field = result.ice if as_dataset else result
    mask = (lon >= -1) & (lon <= 1) & (lat >= 40) & (lat <= 43)
    np.testing.assert_equal(field.values, np.where(mask, data[keep], np.nan))
    np.testing.assert_array_equal(field.time, times[keep])
    if as_dataset:
        np.testing.assert_array_equal(result.time_quality, np.array([10, 11, 12, 13])[keep])
    assert set(read_times) == set(keep)


def test_time_selection_preserves_spatial_extent_for_moving_coordinates():
    times = xr.date_range("2001-01-01", periods=3, calendar="noleap", use_cftime=True)
    lat = np.zeros((3, 2, 3))
    lat[0, 0, 0] = lat[1, 1, 1] = lat[2, 0, 2] = 41.0
    dims = ("time", "y", "x")
    data = xr.DataArray(
        np.arange(18.0).reshape(3, 2, 3),
        dims=dims,
        coords={
            "time": times,
            "y": [0, 1],
            "x": [0, 1, 2],
            "lat": (dims, lat),
            "lon": (dims, np.broadcast_to([-1, 0, 1], lat.shape)),
        },
    )
    area = {"lat_bnds": (40, 42), "lon_bnds": (-2, 2)}
    expected = subset_bbox(data, **area).isel(time=slice(1, 2))
    result = subset_bbox(data, start_date="2001-01-02", end_date="2001-01-02", **area)
    xr.testing.assert_identical(result, expected)
    assert result.sizes == {"time": 1, "y": 2, "x": 3}
    assert result.count().item() == 1
