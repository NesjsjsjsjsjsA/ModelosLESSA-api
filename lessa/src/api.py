import cv2
import numpy as np
import joblib
import requests
import uvicorn

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

import utils as utils

import feedback as feedback

# Variables globales para los modelos en memoria
modelo_lessa = None
referencias_lessa = None

SPRING_BOOT_URL = "http://localhost:8080/api/traducciones/esp32"

def notificar_al_backend(letra: str, confianza: float):
    """Envía silenciosamente el resultado a Java para que se guarde en Supabase"""
    try:
        payload = {"letra": letra, "confianza": confianza}
        respuesta = requests.post(SPRING_BOOT_URL, json=payload, timeout=3)
        if respuesta.status_code == 200:
            print(f"[OK] Backend notificado: {letra} ({confianza}%)")
        else:
            print(f"[ERROR] El backend respondió con código {respuesta.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"[ADVERTENCIA] No hay conexión con Spring Boot: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global modelo_lessa, referencias_lessa
    print("Iniciando API... Cargando modelos de Machine Learning.")
    try:
        # TODO: Cargar aquí los archivos .joblib que genera tu script entrenamiento.py
        modelo_lessa = joblib.load("modelos/lessa.joblib")
        referencias_lessa = joblib.load("modelos/referencias.joblib")
        print("Modelos cargados con éxito.")
    except Exception as e:
        print(f"Aviso: Modelos no encontrados. {e}")
    
    yield # La API se queda escuchando peticiones aquí

app = FastAPI(title="LESSA API", version="1.0", lifespan=lifespan)

@app.post("/analizar-mano")
async def analizar_mano(file: UploadFile = File(...)):
    try:
        # Convertir la foto del ESP32 a un formato que OpenCV entienda
        image_bytes = await file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="La imagen recibida está corrupta o vacía")

        # ---------------------------------------------------------
        # TODO: LÓGICA DE MEDIA PIPE Y PREDICCIÓN
        # 1. Extraer los 129 puntos usando utils.py
        vector = utils.extraer_puntos(img)
        
        # 2. Hacer la predicción (Asegúrate de manejar el caso donde no haya manos)
        prediccion = modelo_lessa.predict([vector])[0]
        confianza = max(modelo_lessa.predict_proba([vector])[0])
        
        consejos = feedback.generar_consejos(vector, referencias_lessa, prediccion)

        # Variables temporales (borrar cuando implementes la lógica de arriba)
        #prediccion = "A"
        #confianza = 0.98
        #consejos = ["Acomoda mejor el pulgar"]

        notificar_al_backend(prediccion, confianza)

        # Responder al ESP32 (o al frontend si se requiere visualización directa)
        return JSONResponse(content={
            "status": "success",
            "seña": prediccion,
            "confianza": float(confianza),
            "consejos": consejos
        })

    except Exception as e:
        print(f"Error interno: {e}")
        raise HTTPException(status_code=500, detail="Error al procesar la imagen en el servidor")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)