import pandas as pd
import os
import json

root_dir = os.path.dirname(os.getcwd())

# Percorsi dataset
path_dataset_parametri = os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\ProcessedDatasets\\')
path_dataset_meteo = {
    "2020": os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2020\\data_2020.csv'),
    "2021": os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2021\\data_2021.csv'),
    "2022": os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2022\\data_2022.csv'),
    "2023": os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2023\\converted_csv\\data_2023.csv'),
    "2024": os.path.join(root_dir, 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2024\\data_2024.csv')
}

full_dir_path = os.path.join(os.getcwd(), "ModelloHealth\\data\\model_pollution_forecast\\MergedDatasets")

# Carico il matching stazioni
with open("ModelloHealth\\src\\model_pollution_forecast\\PreprocessingDataset\\map_match.json", "r") as f:
    dati_match = json.load(f)
df_match = pd.DataFrame(dati_match)
df_match["station_lat"] = df_match["station_coords"].apply(lambda x: round(x[0], 6))
df_match["station_lon"] = df_match["station_coords"].apply(lambda x: round(x[1], 6))
df_match["meteo_lat"] = df_match["meteo_coords"].apply(lambda x: round(x[0], 6))
df_match["meteo_lon"] = df_match["meteo_coords"].apply(lambda x: round(x[1], 6))

fasce_orarie = ["11:00:00"]
chunksize = 200_000 

for file_name in os.listdir(path_dataset_parametri):
    file_path = os.path.join(path_dataset_parametri, file_name)
    df_stazioni = pd.read_csv(file_path, sep=',')
    df_stazioni["data_di_misurazione"] = pd.to_datetime(df_stazioni["data_di_misurazione"])

    stazioni_matched = pd.merge(
        df_stazioni,
        df_match[["station_lat", "station_lon", "meteo_lat", "meteo_lon"]],
        left_on=["Latitude", "Longitude"],
        right_on=["station_lat", "station_lon"],
        how="inner"
    )

    anno = file_name.split("_")[1].split(".")[0]
    meteo_file = path_dataset_meteo[anno]

    merged_list = []

    # Leggo il CSV meteo a chunk e filtro per fascia oraria
    for chunk in pd.read_csv(meteo_file, sep=',', chunksize=chunksize, parse_dates=["time"]):

        chunk['time'] = pd.to_datetime(chunk['time'], errors='coerce')

        chunk = chunk[chunk["time"].dt.strftime("%H:%M:%S").isin(fasce_orarie)]

        stazioni_matched_copy = stazioni_matched.copy()
        for fascia in fasce_orarie:
            stazioni_matched_copy["data_di_misurazione"] = pd.to_datetime(
                stazioni_matched_copy["data_di_misurazione"].dt.strftime("%Y-%m-%d") + " " + fascia
            )

            merged = pd.merge(
                stazioni_matched_copy,
                chunk,
                left_on=["data_di_misurazione", "meteo_lat", "meteo_lon"],
                right_on=["time", "latitude", "longitude"],
                how="inner"
            )
            merged_list.append(merged)

    df_finale_anno = pd.concat(merged_list, ignore_index=True)
    df_finale_anno = df_finale_anno.drop(columns=["station_lat", "station_lon", "meteo_lat", "meteo_lon", "time", "latitude", "longitude", "valid_time", "sst"], errors='ignore')
    df_finale_anno = df_finale_anno.sort_values(by=["data_di_misurazione", "id_station"]).reset_index(drop=True)

    df_finale_anno['mese'] = pd.to_datetime(df_finale_anno["data_di_misurazione"]).dt.month

    for col in df_finale_anno.columns:
        if col.endswith("_valore_inquinante_misurato"):
            df_finale_anno[col] = df_finale_anno.groupby(['mese', 'Latitude', 'Longitude'])[col].transform(lambda x: x.fillna(x.median()))
            df_finale_anno[col] = df_finale_anno.groupby(['mese'])[col].transform(lambda x: x.fillna(x.median()))
            df_finale_anno[col] = df_finale_anno[col].round(0)
        if col == "step":
            df_finale_anno[col] = df_finale_anno[col].astype(str).str.replace(" days", "").str.strip()

    os.makedirs(full_dir_path, exist_ok=True)
    file_path = os.path.join(full_dir_path, "ModelloHealth\\data\\model_pollution_forecast\\MergedDataset_" + anno)
    df_finale_anno.to_csv(file_path, index=False, na_rep="null")

# Unisco tutti i file annuali
df_list = [pd.read_csv(os.path.join(full_dir_path, f), low_memory=False) for f in os.listdir(full_dir_path)]
df_finale = pd.concat(df_list, ignore_index=True).sort_values(by=["data_di_misurazione", "id_station"]).reset_index(drop=True)
df_finale["data_di_misurazione"] = pd.to_datetime(df_finale["data_di_misurazione"], errors="coerce")
df_finale["data_di_misurazione"] = df_finale["data_di_misurazione"].dt.floor("D")
dataset_path = os.path.join(root_dir,"ModelloHealth", "data", "model_pollution_forecast" , "Dataset.csv")
df_finale.to_csv(dataset_path, index=False, na_rep="null")
