import base64
import threading

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import feedback
import utils
from config import MODELO, REFERENCIAS

modelo = joblib.load(MODELO)
refs = joblib.load(REFERENCIAS)
CLASES = list(modelo.classes_)

# static_image_mode=True: cada petición es una foto suelta, no un video
detector = utils.mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                                model_complexity=0, min_detection_confidence=0.5)
candado = threading.Lock()  # MediaPipe no se puede usar desde dos hilos a la vez

app = FastAPI(title="LESSA IA")


class PrediccionRequest(BaseModel):
    imagen: str  # JPEG o PNG en base64, sin el prefijo "data:image/...;base64,"
    sena: str    # seña que eligió el usuario, ej. "A"


@app.post("/predict")
def predict(req: PrediccionRequest):
    sena = req.sena.strip().upper()
    if sena not in CLASES:
        raise HTTPException(400, f"El modelo no conoce la seña '{sena}'")

    try:
        datos = np.frombuffer(base64.b64decode(req.imagen), np.uint8)
    except ValueError:
        raise HTTPException(400, "La imagen no es base64 válido")
    img = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "La imagen está corrupta o no es JPEG/PNG")

    with candado:
        vector, _ = utils.extraer(img, detector)

    if vector is None:
        return {"porcentaje": 0.0, "mano_detectada": False,
                "logs": ["No se ve tu mano; acércala a la cámara"]}

    probs = modelo.predict_proba(np.array([vector]))[0]
    porcentaje = round(float(probs[CLASES.index(sena)]) * 100, 1)
    logs = feedback.generar_consejos(vector, refs[sena])
    return {"porcentaje": porcentaje, "mano_detectada": True, "logs": logs}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)