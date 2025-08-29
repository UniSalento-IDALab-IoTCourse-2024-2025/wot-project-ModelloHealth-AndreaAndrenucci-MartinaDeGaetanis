import pandas as pd
import os
import matplotlib.pyplot as plt

root_dir = os.path.dirname(os.getcwd())
path_dataset = 'ModelloHealth\\data\\model_pollution_forecast\\Dataset.csv'
percorso_dataset = os.path.join(root_dir, path_dataset)

df = pd.read_csv(percorso_dataset)

df['data_di_misurazione'] = pd.to_datetime(df['data_di_misurazione'])

elenco_parametri = ['NO2', 'O3', 'PM10', 'PM2.5', 'SO2']

for param in elenco_parametri:
    df_subset = df[['data_di_misurazione', f'{param}_valore_inquinante_misurato']].copy()
    df_subset = df_subset.drop_duplicates()
    df_subset['Anno'] = df_subset['data_di_misurazione'].dt.year
    annual_median = df_subset.groupby('Anno')[f'{param}_valore_inquinante_misurato'].median().reset_index()

    plt.figure(figsize=(30, 10))
    plt.plot(annual_median['Anno'], annual_median[f'{param}_valore_inquinante_misurato'], marker='o', linestyle='-', color='blue')
    plt.title(f'Variazione di {param} nel tempo')
    plt.xlabel('Anno')
    plt.ylabel(f'{param}_valore_inquinante_misurato')
    plt.grid(True)
    plt.show()