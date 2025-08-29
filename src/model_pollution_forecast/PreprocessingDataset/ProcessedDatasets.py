import pandas as pd
import numpy as np
import os

from sklearn.neighbors import BallTree

root_dir = os.path.dirname(os.getcwd())

dir_name = "ProcessedDatasets"
full_dir_path = os.path.join(os.getcwd(),'data', 'model_pollution_forecast', dir_name)

path_dataset_parametri_2023 = 'ModelloHealth\\data\\model_pollution_forecast\\Datasets 2023\\Anno2023\\'
percorso_dataset_parametri_2023 = os.path.join(root_dir, path_dataset_parametri_2023)


#Creazione del DataFrame per il 2023
df_list = []
for file_name in os.listdir(percorso_dataset_parametri_2023):
    file_path = os.path.join(percorso_dataset_parametri_2023, file_name)
    df_mese = pd.read_csv(file_path, low_memory=False)
    df_list.append(df_mese)
df_finale_2023 = pd.concat(df_list, ignore_index=True)
path_dataset_2023 = os.path.join(root_dir,"ModelloHealth" , "data", "model_pollution_forecast" , "Datasets 2023", "Anno2023", "Anno2023.csv")
df_finale_2023.to_csv(path_dataset_2023, index=False)


anni_parametri = ["2020", "2021", "2022", "2023", "2024"]
for anno in anni_parametri:
    path_dataset_parametri = os.path.join(root_dir,"ModelloHealth", "data", "model_pollution_forecast" , "Datasets " + anno)
    
    if anno == "2023":
        path_dataset_parametri = os.path.join(path_dataset_parametri, "Anno2023")
    
    path_dataset_parametri = os.path.join(path_dataset_parametri, "Anno" + anno + ".csv")

    df = pd.read_csv(path_dataset_parametri, sep=',')

    df_melted = df.melt(id_vars=["data_di_misurazione", "id_station", "denominazione", "comune", "provincia", "Longitude", "Latitude", "tipologia_di_area", "tipologia_di_stazione", "rete", "interesse_rete", "inquinante_misurato"], value_vars=["valore_inquinante_misurato", "limite", "unita_misura", "superamenti", "indice_qualita", "classe_qualita"])

    cols_to_fill = ["tipologia_di_area", "tipologia_di_stazione"]
    df_melted[cols_to_fill] = df_melted[cols_to_fill].fillna("missing")
    
    pivot = df_melted.pivot_table(
        index=["data_di_misurazione", "id_station", "denominazione", "comune", "provincia", "Longitude", "Latitude", "tipologia_di_area", "tipologia_di_stazione", "rete", "interesse_rete"],
        columns=["inquinante_misurato", "variable"],
        values="value",
        aggfunc="first"
    )

    pivot.columns = [f"{inquinante}_{campo}" for inquinante, campo in pivot.columns]
    pivot = pivot.reset_index()
    pivot[cols_to_fill] = pivot[cols_to_fill].replace("missing", pd.NA)

    iqa_cols = [col for col in pivot.columns if "_indice_qualita" in col]
    class_cols = [col for col in pivot.columns if "_classe_qualita" in col]

    pivot["max_indice_qualita"] = pivot[iqa_cols].apply(pd.to_numeric, errors="coerce").max(axis=1)

    def get_classe_qualita_massima(row):
        max_iqa = row["max_indice_qualita"]
        for col in iqa_cols:
            if pd.to_numeric(row[col], errors="coerce") == max_iqa:
                return row[col.replace("indice_qualita", "classe_qualita")]
        return None

    pivot["indice_qualita"] = pivot['max_indice_qualita']
    pivot["classe_qualita"] = pivot.apply(get_classe_qualita_massima, axis=1)
    pivot = pivot.drop(columns=["max_indice_qualita"] + iqa_cols + class_cols)

    black_carb = [col for col in pivot.columns if col.startswith("BLACK CARB_")]
    limite_cols = [col for col in pivot.columns if col.endswith("_limite")]
    superamenti_cols = [col for col in pivot.columns if col.endswith("_superamenti")]
    pivot = pivot.drop(columns=black_carb + limite_cols + superamenti_cols)

    for col in pivot.columns:
        if col.endswith("_unita_misura"):
            first_valid = pivot[col].dropna().iloc[0]
            pivot[col] = pivot[col].ffill().fillna(first_valid)

    def riempi_valori_nulli(row):
        if pd.isnull(row["tipologia_di_area"]) and pd.isnull(row["tipologia_di_stazione"]):
            if row["interesse_rete"] == "PRIVATO":
                row["tipologia_di_area"] = "Suburbana"
                row["tipologia_di_stazione"] = "Industriale"
            elif row["interesse_rete"] == "PUBBLICO":
                row["tipologia_di_area"] = "Urbana"
                row["tipologia_di_stazione"] = "Traffico"
        return row

    pivot = pivot.apply(riempi_valori_nulli, axis=1)

    pivot["data_di_misurazione"] = pivot["data_di_misurazione"].astype(str).str.strip()
    pivot["data_di_misurazione"] = pivot["data_di_misurazione"].str.extract(r"(^\d{4}-\d{2}-\d{2})")

    #Eliminare i null dalla colonna "indice_qualita" e "classe_qualita"
    subset_stazioni = pivot.drop_duplicates(subset=["id_station"])
    subset_stazioni = subset_stazioni[
        subset_stazioni["indice_qualita"].notnull() & 
        subset_stazioni["classe_qualita"].notnull()
    ]

    stazioni_coords_rad = np.radians(subset_stazioni[["Latitude", "Longitude"]].values)
    tree = BallTree(stazioni_coords_rad, metric="haversine")

    def fill_qualita(row):
        if pd.isnull(row["indice_qualita"]) and pd.isnull(row["classe_qualita"]):
            lat_lon_rad = np.radians([[row["Latitude"], row["Longitude"]]])
            distanze, indici = tree.query(lat_lon_rad, k=1)
            indice_stazione_vicina = indici[0][0]
            stazione_vicina = subset_stazioni.iloc[indice_stazione_vicina]
            
            row["indice_qualita"] = stazione_vicina["indice_qualita"]
            row["classe_qualita"] = stazione_vicina["classe_qualita"]
        
        return row

    pivot = pivot.apply(fill_qualita, axis=1)


    os.makedirs(full_dir_path, exist_ok=True)
    file_path = os.path.join(full_dir_path, "ProcessedDataset_" + anno + ".csv")
    pivot.to_csv(file_path, index=False)


    
