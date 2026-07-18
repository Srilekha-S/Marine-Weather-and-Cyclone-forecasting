import xarray as xr

# Provide your NetCDF file paths here
files = {
    "wind": r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\cleaned\ERA5_Wind_ArabianSea_2018_2023_merged.nc",
    "swh": r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\cleaned\cleaned_era5_swh_2018_2023_arabian_sea.nc",
    "precip": r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\cleaned\merged_precipitation_2018_2023.nc",
    "sst": r"C:\Users\srile\OneDrive\Documents\one drive\OneDrive\Desktop\final year dataset\data\cleaned\preprocessed_sst_arabian_sea.nc"
}

# Collect all variable names
all_vars = {}

for name, path in files.items():
    try:
        ds = xr.open_dataset(path)
        vars_in_file = list(ds.data_vars)
        all_vars[name] = vars_in_file
        print(f"\n{name} file variables ({path}): {vars_in_file}")
    except Exception as e:
        print(f"\nError loading {name} ({path}): {e}")

# Check common variables
common_vars = set.intersection(*[set(v) for v in all_vars.values()])
print(f"\nCommon variables across all files: {common_vars}")

# Warn about missing or unmatched variables
for name, vars_in_file in all_vars.items():
    missing = common_vars - set(vars_in_file)
    if missing:
        print(f"⚠️ {name} is missing variables: {missing}")
    else:
        print(f"{name} contains all common variables ✅")
