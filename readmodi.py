import xarray as xr
import h5py
import os

file_path = r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\raw\sst\22f9e7899225d88fecfe3abf17cd18f4.nc"

# Try xarray first (works if NetCDF inside)
try:
    ds = xr.open_dataset(file_path, engine="h5netcdf")  # or engine="netcdf4"
    print("Dataset variables:", list(ds.data_vars))
    print("Coordinates:", list(ds.coords))
except Exception as e:
    print("xarray failed:", e)

# If xarray fails, try h5py (for HDF5-based)
try:
    with h5py.File(file_path, 'r') as f:
        print("Top-level keys in the file:", list(f.keys()))
        for key in f.keys():
            print(f"{key}: shape {f[key].shape}, dtype {f[key].dtype}")
except Exception as e:
    print("h5py failed:", e)

