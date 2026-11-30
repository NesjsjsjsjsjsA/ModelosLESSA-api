import numpy as np
from utils import angulos_mano, NOMBRES_DEDOS

UMBRAL = 25  # grados de diferencia para avisar

# Nombre que ve el usuario para cada bloque del vector.
# MediaPipe etiqueta las manos suponiendo que la imagen viene en espejo (cámara selfie),
# pero los cuadros llegan sin voltear (ver utils.extraer). Por eso el bloque "izq"
# corresponde a la mano DERECHA del usuario y el bloque "der" a la IZQUIERDA.
# Solo cambia el texto: el modelo y las referencias siguen usando la misma convención.
LADOS = (("izq", 0, "derecha"), ("der", 63, "izquierda"))


def generar_consejos(vector, ref):
    """Compara el vector del usuario con la referencia de la seña objetivo."""
    v = np.array(vector, dtype=float)
    consejos = []
    for nombre, ini, lado in LADOS:
        bloque = v[ini:ini + 63]
        usa_mano = np.abs(bloque).sum() > 0

        if ref[f"activa_{nombre}"] < 0.5:
            if usa_mano:
                consejos.append(f"Esta seña no usa la mano {lado}: bájala.")
            continue
        if not usa_mano:
            consejos.append(f"Muestra la mano {lado} frente a la cámara.")
            continue

        dif = angulos_mano(bloque) - ref[nombre]
        for i, dedo in enumerate(NOMBRES_DEDOS):
            if dif[i] > UMBRAL:
                consejos.append(f"Mano {lado}: dobla más el {dedo}.")
            elif dif[i] < -UMBRAL:
                consejos.append(f"Mano {lado}: extiende más el {dedo}.")

    return consejos or ["¡Muy bien! Tu seña se ve correcta."]