import pandas as pd
import numpy as np
import os
import json
from sklearn.neighbors import BallTree

root_dir = os.path.dirname(os.getcwd())

path_dataset_parametri_2020 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2020\\'
percorso_dataset_parametri_2020 = os.path.join(root_dir, path_dataset_parametri_2020)

path_dataset_parametri_2021 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2021\\'
percorso_dataset_parametri_2021 = os.path.join(root_dir, path_dataset_parametri_2021)

path_dataset_parametri_2022 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2022\\'
percorso_dataset_parametri_2022 = os.path.join(root_dir, path_dataset_parametri_2022)

path_dataset_parametri_2023 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2023\\Anno2023\\'
percorso_dataset_parametri_2023 = os.path.join(root_dir, path_dataset_parametri_2023)

path_dataset_parametri_2024 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2024\\'
percorso_dataset_parametri_2024 = os.path.join(root_dir, path_dataset_parametri_2024)

path_dataset_meteo = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2023\\converted_csv\\'
percorso_dataset_meteo = os.path.join(root_dir, path_dataset_meteo)

soglia_raggio_km = 16.5
terra_raggio_km = 6371.0

path_file_parametri_2020 = os.path.join(percorso_dataset_parametri_2020, 'Anno2020.csv')
path_file_parametri_2021 = os.path.join(percorso_dataset_parametri_2021, 'Anno2021.csv')
path_file_parametri_2022 = os.path.join(percorso_dataset_parametri_2022, 'Anno2022.csv')
path_file_parametri_2023 = os.path.join(percorso_dataset_parametri_2023, 'Gennaio2023.csv')
path_file_parametri_2024 = os.path.join(percorso_dataset_parametri_2024, 'Anno2024.csv')
path_file_meteo = os.path.join(percorso_dataset_meteo, 'data_2023.csv')

df_parametri_2020 = pd.read_csv(path_file_parametri_2020, sep=',')
df_parametri_2021 = pd.read_csv(path_file_parametri_2021, sep=',')
df_parametri_2022 = pd.read_csv(path_file_parametri_2022, sep=',')
df_parametri_2023 = pd.read_csv(path_file_parametri_2023, sep=',')
df_parametri_2024 = pd.read_csv(path_file_parametri_2024, sep=',')
df_parametri = pd.concat([df_parametri_2020, df_parametri_2021, df_parametri_2022, df_parametri_2023, df_parametri_2024], ignore_index=True)
df_meteo = pd.read_csv(path_file_meteo, sep=',')

#Calcolo del numero di stazioni
num_stazioni = df_parametri["id_station"].nunique()
for station in df_parametri["id_station"].unique():
    print(f"{station}")

print(f"Numero di stazioni uniche: {num_stazioni}")

subset_stazioni = df_parametri.drop_duplicates(subset=["id_station"])
subset_meteo = df_meteo.head(170).copy()

mappa_match = {}

stazioni_coords = np.radians(subset_stazioni[["Latitude", "Longitude"]].values)
meteo_coords = np.radians(subset_meteo[["latitude", "longitude"]].values)

tree = BallTree(meteo_coords, metric="haversine")

raggio_rad = soglia_raggio_km / terra_raggio_km

distanze, indici = tree.query(stazioni_coords, k=1)

mappa_match = {}

for i, (dist_rad, idx) in enumerate(zip(distanze[:, 0], indici[:, 0])):
    if dist_rad <= raggio_rad:
        station_coords = tuple(float(x) for x in subset_stazioni.iloc[i][["Latitude", "Longitude"]])
        meteo_coords = subset_meteo.iloc[idx][["latitude", "longitude"]].tolist()
        mappa_match[station_coords] = meteo_coords

dati_json = []

for station_coords, meteo_coords in mappa_match.items():
    mask = (subset_stazioni["Latitude"] == station_coords[0]) & \
           (subset_stazioni["Longitude"] == station_coords[1])
    
    row = subset_stazioni[mask].iloc[0]
    id_station = str(row["id_station"])

    dati_json.append({
        "id_station": id_station,
        "station_coords": list(station_coords),
        "meteo_coords": meteo_coords
    })

# Salvataggio del file
with open("map_match.json", "w") as f:
    f.write("[\n")
    for i, item in enumerate(dati_json):
        f.write("  {\n")
        f.write(f'    "id_station": {json.dumps(item["id_station"])},\n')
        f.write(f'    "station_coords": {json.dumps(item["station_coords"])},\n')
        f.write(f'    "meteo_coords": {json.dumps(item["meteo_coords"])}\n')
        f.write("  }")
        if i < len(dati_json) - 1:
            f.write(",\n")
        else:
            f.write("\n")
    f.write("]\n")

