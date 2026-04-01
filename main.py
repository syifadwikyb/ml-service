from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

print("Sedang memuat model ETA...")
model_eta = joblib.load("model_eta.joblib")
print("Model berhasil dimuat! Siap menerima tugas.")

class DataDariBus(BaseModel):
    remaining_halte_count: int
    distance_to_target: float
    rolling_speed_30s: float
    hour_of_day: int
    day_of_week: int


@app.post("/prediksi")
def hitung_eta_pakai_ml(data: DataDariBus):
    
    tabel_data = pd.DataFrame([{
        "remaining_halte_count": data.remaining_halte_count,
        "distance_to_target": data.distance_to_target,
        "rolling_speed_30s": data.rolling_speed_30s,
        "hour_of_day": data.hour_of_day,
        "day_of_week": data.day_of_week
    }])
    
    hasil_tebakan = model_eta.predict(tabel_data)
    
    print(">>> DATA INPUT:", tabel_data.to_dict(orient="records"))
    print(">>> HASIL ASLI ML:", hasil_tebakan[0])
    
    eta_detik_final = int(hasil_tebakan[0])
    
    if eta_detik_final < 0:
        eta_detik_final = 0
        
    return {
        "pesan": "Sukses diprediksi oleh Machine Learning",
        "jarak_meter": data.distance_to_target, 
        "eta_detik": eta_detik_final
    }