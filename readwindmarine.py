import xarray as xr
import os

# Folder containing your .nc files
folder_path = r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\raw\wind_marine"

# List all .nc files
nc_files = [f for f in os.listdir(folder_path) if f.endswith('.nc')]

for nc_file in nc_files:
    file_path = os.path.join(folder_path, nc_file)
    print(f"\n--- File: {nc_file} ---")
    
    ds = xr.open_dataset(file_path)
    
    # Dataset attributes
    print("\nDataset Attributes:")
    for attr, val in ds.attrs.items():
        print(f" - {attr}: {val}")
    
    # Coordinates
    print("\nCoordinates:")
    for coord in ds.coords:
        print(f" - {coord}: shape {ds[coord].shape}, dtype {ds[coord].dtype}")
        if 'units' in ds[coord].attrs:
            print(f"   units: {ds[coord].attrs['units']}")
    
    # Data variables
    print("\nData Variables:")
    for var in ds.data_vars:
        print(f" - {var}: shape {ds[var].shape}, dtype {ds[var].dtype}")
        for attr, val in ds[var].attrs.items():
            print(f"   {attr}: {val}")
    
    # Optional: print first few values
    print("\nSample data (first 5 values of each variable if possible):")
    for var in ds.data_vars:
        data = ds[var].values
        if data.ndim == 1:
            print(f"{var}: {data[:5]}")
        elif data.ndim >= 2:
            print(f"{var}: {data[:5, :5]}")
