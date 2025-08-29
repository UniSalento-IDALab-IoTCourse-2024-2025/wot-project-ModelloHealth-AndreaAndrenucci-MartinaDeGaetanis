import os
import cfgrib
import pandas as pd
import xarray as xr

root_dir = os.path.dirname(os.getcwd())
path_dir_grib = 'ModelloHealth\\data\\model_pollution_forecast\\DatasetsGRIB\\'
percorso_dir_grib = os.path.join(root_dir, path_dir_grib)
print(percorso_dir_grib)

for file_name_grib in os.listdir(percorso_dir_grib):
    file_grib = os.path.join(percorso_dir_grib, file_name_grib)
    anno = file_name_grib.split("_")[1].split(".")[0]
    dir_name = "Datasets " + anno
    full_dir_path = os.path.join(os.getcwd(),'data', 'model_pollution_forecast', dir_name)
    print(full_dir_path)
    os.makedirs(full_dir_path, exist_ok=True)

    # Apri il file GRIB
    ds = xr.open_dataset(file_grib, engine="cfgrib")

    # Converti in DataFrame
    df = ds.to_dataframe().reset_index()

    #Esporta in CSV
    file_csv_path = os.path.join(full_dir_path, file_name_grib.replace('.grib', '.csv'))
    df.to_csv(file_csv_path, index=False)

    for file in os.listdir(percorso_dir_grib):
        if file.endswith('.idx'):
            idx_path = os.path.join(percorso_dir_grib, file)
            os.remove(idx_path)
            break

