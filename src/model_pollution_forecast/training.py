import numpy as np
import pandas as pd
import os
import sys

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf

Input = tf.keras.layers.Input
LSTM = tf.keras.layers.LSTM
Dense = tf.keras.layers.Dense
Concatenate = tf.keras.layers.Concatenate
Dropout = tf.keras.layers.Dropout
Model = tf.keras.models.Model
EarlyStopping = tf.keras.callbacks.EarlyStopping
ModelCheckpoint = tf.keras.callbacks.ModelCheckpoint
LoadModel = tf.keras.models.load_model

from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import pickle
from datetime import timedelta, date, datetime
import warnings
from tqdm import tqdm
sys.path.append(os.path.abspath('src'))
from utils.MeteoForecast import generate_single_day_forecast

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')


callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint("best_model.keras", monitor="val_loss", save_best_only=True)
]


# -----------------------------
# Creazione delle sequenze per ogni stazione
# -----------------------------
def create_sequences_multi_station(df, sequence_length, train_ratio=0.8, future_year=2035):

    if df['data_di_misurazione'].dtype == 'object':
        df['data_di_misurazione'] = pd.to_datetime(df['data_di_misurazione'])

    pollutant_cols = ['PM2.5', 'PM10', 'NO2', 'O3', 'SO2']
    meteo_cols = ['temperature', 'humidity', 'wind_speed']

    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)

    pollutant_scaler = MinMaxScaler()
    meteo_scaler = MinMaxScaler()
    coord_scaler = MinMaxScaler()
    year_scaler = MinMaxScaler(feature_range=(0, 1))

    pollutant_scaler.fit(df[pollutant_cols])
    meteo_scaler.fit(df[meteo_cols])

    coord_scaler.fit(df[['Latitude', 'Longitude']])

    year_scaler.fit(pd.DataFrame({'year': range(df['year'].min(), future_year + 1)}))

    results = {}
    grouped = df.groupby(['Latitude', 'Longitude'])

    for (lat, lon), station_data in grouped:
        station_data = station_data.sort_values('data_di_misurazione').reset_index(drop=True)

        if len(station_data) <= sequence_length:
            continue

        split_idx = int(len(station_data) * train_ratio)
        train_df = station_data.iloc[:split_idx].copy()
        val_df = station_data.iloc[split_idx:].copy()

        def make_seq(df_input):
            X_seq, X_meteo, X_temp, X_spatial, y = [], [], [], [], []
            pollutants_scaled = pollutant_scaler.transform(df_input[pollutant_cols])
            meteo_scaled = meteo_scaler.transform(df_input[meteo_cols])
            coord_scaled = coord_scaler.transform([[lat, lon]])[0]

            for i in range(len(df_input) - sequence_length):
                X_seq.append(pollutants_scaled[i:i+sequence_length])

                X_meteo.append(meteo_scaled[i+sequence_length])

                year_val = df_input['year'].iloc[i+sequence_length]
                year_norm = year_scaler.transform([[year_val]])[0][0]

                month_sin = df_input['month_sin'].iloc[i+sequence_length]
                month_cos = df_input['month_cos'].iloc[i+sequence_length]
                day_sin = df_input['day_sin'].iloc[i+sequence_length]
                day_cos = df_input['day_cos'].iloc[i+sequence_length]
                X_temp.append([year_norm, month_sin, month_cos, day_sin, day_cos])

                X_spatial.append(coord_scaled)

                y.append(pollutants_scaled[i+sequence_length])

            return (np.array(X_seq), np.array(X_meteo), np.array(X_temp),
                    np.array(X_spatial), np.array(y))

        train_seq = make_seq(train_df)
        val_seq = make_seq(val_df)

        results[f"{lat}_{lon}"] = {
            "train": {
                "X_seq": train_seq[0],
                "X_meteo": train_seq[1],
                "X_temp": train_seq[2],
                "X_spatial": train_seq[3],
                "y": train_seq[4],
            },
            "val": {
                "X_seq": val_seq[0],
                "X_meteo": val_seq[1],
                "X_temp": val_seq[2],
                "X_spatial": val_seq[3],
                "y": val_seq[4],
            },
        }

    return results, pollutant_scaler, meteo_scaler, coord_scaler, year_scaler


# -----------------------------
# Creazione modello
# -----------------------------
def create_model(sequence_length, n_pollutants=5, n_meteo=3, n_temporal=5, n_spatial=2):
    # Sequenze inquinanti
    pollutant_input = Input(shape=(sequence_length, n_pollutants))
    lstm_out = LSTM(64)(pollutant_input)
    lstm_out = Dropout(0.2)(lstm_out)

    # Meteo
    meteo_input = Input(shape=(n_meteo,))
    meteo_dense = Dense(32, activation='relu')(meteo_input)

    # Temporale
    temporal_input = Input(shape=(n_temporal,))
    temporal_dense = Dense(16, activation='relu')(temporal_input)

    # Spaziale
    spatial_input = Input(shape=(n_spatial,))
    spatial_dense = Dense(32, activation='relu')(spatial_input)

    # Concatenate
    combined = Concatenate()([lstm_out, meteo_dense, temporal_dense, spatial_dense])
    dense1 = Dense(128, activation='relu')(combined)
    dense1 = Dropout(0.2)(dense1)
    output = Dense(n_pollutants)(dense1)

    model = Model(inputs=[pollutant_input, meteo_input, temporal_input, spatial_input], outputs=output)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


# -----------------------------
# Estrazione coordinate uniche dal dataset
# -----------------------------
def extract_unique_coordinates_from_dataset(data):
    
    unique_coords = data[['Longitude', 'Latitude']].drop_duplicates().reset_index(drop=True)
    
    unique_coords['station_id'] = unique_coords.index
    
    unique_coords.to_csv('training_coordinates.csv', index=False)
    
    return unique_coords


# -----------------------------
# Aggiornamento delle sequenze giorno per giorno dal 2024-12-31 fino a oggi
# per tutte le stazioni usando le ultime sequenze salvate
# -----------------------------
def predict_until_today():

    # Caricamento modello e scaler
    model = LoadModel("best_model.keras")

    with open("last_sequences.pkl", "rb") as f:
        last_sequences = pickle.load(f)

    with open("meteo_scaler.pkl", "rb") as f:
        meteo_scaler = pickle.load(f)

    with open("pollutant_scaler.pkl", "rb") as f:
        pollutant_scaler = pickle.load(f)

    with open("coord_scaler.pkl", "rb") as f:
        coord_scaler = pickle.load(f)

    with open("year_scaler.pkl", "rb") as f:
        year_scaler = pickle.load(f)

    # Funzione per ottenere meteo scalato
    def get_scaled_meteo(lat, lon, target_date):
        meteo_dict = generate_single_day_forecast(lat, lon, target_date)
        meteo_array = np.array([meteo_dict['temperature'], meteo_dict['humidity'], meteo_dict['wind_speed']])
        return meteo_scaler.transform(meteo_array.reshape(1, -1))

    coords_df = pd.read_csv('training_coordinates.csv')

    # Predizioni autoregressive
    start_date = datetime(2024, 12, 31)
    end_date = datetime.today()

    updated_sequences = {}

    for idx, row in coords_df.iterrows():
        lat = row['Latitude']
        lon = row['Longitude']
        station_id = f"{lat}_{lon}"

        print(f"🔄 Processando stazione {idx+1}/{len(coords_df)}: Latitude={lat}, Longitude={lon}")

        if station_id in last_sequences:
            X_seq = last_sequences[station_id]["X_seq"]
        else:
            continue

        X_spatial_scaled = coord_scaler.transform([[lat, lon]])

        current_date = start_date
        while current_date <= end_date:
            month_sin = np.sin(2 * np.pi * current_date.month / 12)
            month_cos = np.cos(2 * np.pi * current_date.month / 12)
            day_sin = np.sin(2 * np.pi * current_date.day / 31)
            day_cos = np.cos(2 * np.pi * current_date.day / 31)

            year_norm = year_scaler.transform([[current_date.year]])[0][0]

            X_temp = np.expand_dims([year_norm, month_sin, month_cos, day_sin, day_cos], axis=0)

            X_meteo = get_scaled_meteo(lat, lon, current_date)

            X_spatial = np.expand_dims(X_spatial_scaled[0], axis=0)

            pred_scaled = model.predict([X_seq[np.newaxis, :, :], X_meteo, X_temp, X_spatial], verbose=0)

            X_seq = np.vstack([X_seq[1:], pred_scaled])

            current_date += timedelta(days=1)

        updated_sequences[station_id] = {"X_seq": X_seq}

    with open("last_sequences_updated.pkl", "wb") as f:
        pickle.dump(updated_sequences, f)

    return updated_sequences




# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    root_dir = os.path.dirname(os.getcwd())
    path_dataset = 'ModelloHealth\\data\\model_pollution_forecast\\DatasetHealth.csv'
    percorso_dataset = os.path.join(root_dir, path_dataset)

    df = pd.read_csv(percorso_dataset, parse_dates=['data_di_misurazione'])

    sequence_length = 30
    results, pollutant_scaler, meteo_scaler, coord_scaler, year_scaler = create_sequences_multi_station(df, sequence_length)
    
    last_sequences = {}
    for station_id, r in results.items():
        last_sequences[station_id] = {
            "X_seq": r["train"]["X_seq"][-1]
        }

    with open("last_sequences.pkl", "wb") as f:
        pickle.dump(last_sequences, f)
    
    # Salvataggio degli scaler
    with open("pollutant_scaler.pkl", "wb") as f:
        pickle.dump(pollutant_scaler, f)

    with open("meteo_scaler.pkl", "wb") as f:
        pickle.dump(meteo_scaler, f)
    
    with open("coord_scaler.pkl", "wb") as f:
        pickle.dump(coord_scaler, f)

    with open("year_scaler.pkl", "wb") as f:
        pickle.dump(year_scaler, f)


    # Concatenazione di tutte le stazioni
    X_seq_train = np.vstack([r["train"]["X_seq"] for r in results.values()])
    X_meteo_train = np.vstack([r["train"]["X_meteo"] for r in results.values()])
    X_temp_train = np.vstack([r["train"]["X_temp"] for r in results.values()])
    X_spatial_train = np.vstack([r["train"]["X_spatial"] for r in results.values()])
    y_train = np.vstack([r["train"]["y"] for r in results.values()])

    X_seq_val = np.vstack([r["val"]["X_seq"] for r in results.values()])
    X_meteo_val = np.vstack([r["val"]["X_meteo"] for r in results.values()])
    X_temp_val = np.vstack([r["val"]["X_temp"] for r in results.values()])
    X_spatial_val = np.vstack([r["val"]["X_spatial"] for r in results.values()])
    y_val = np.vstack([r["val"]["y"] for r in results.values()])

    model = create_model(sequence_length)
    history = model.fit(
        [X_seq_train, X_meteo_train, X_temp_train, X_spatial_train],
        y_train,
        validation_data=([X_seq_val, X_meteo_val, X_temp_val, X_spatial_val], y_val),
        epochs=50,
        batch_size=32,
        callbacks=callbacks
    )


    predict_until_today()


    plt.figure(figsize=(14,5))

    # Grafico: MSE Loss
    plt.subplot(1,2,1)
    plt.plot(history.history['loss'], label='Training Loss', marker='o', color='blue')
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Validation Loss', marker='x', color='red')
    plt.title('Andamento MSE Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)

    # Grafico: MAE
    plt.subplot(1,2,2)
    if 'mae' in history.history:
        plt.plot(history.history['mae'], label='Training MAE', marker='o', color='green')
    if 'val_mae' in history.history:
        plt.plot(history.history['val_mae'], label='Validation MAE', marker='x', color='orange')
    plt.title('Andamento MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()
