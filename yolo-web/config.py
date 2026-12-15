"""
Configuración de EcoVisión (proyecto "Reciclaje en clase").

Vuestro modelo es un RF-DETR Nano entrenado en Roboflow (weights.pt).
Ya está todo configurado con las clases de vuestro dataset; solo hay que
tocar esto si re-entrenáis con otras clases o cambiáis el nombre del archivo.
"""

# Ruta a los pesos del modelo
MODEL_PATH = "weights.pt"

# Variante de RF-DETR con la que se entrenó (la vuestra es Nano)
MODEL_SIZE = "nano"   # nano | small | medium | base | large

# Nombres de las clases en el orden del export COCO de Roboflow (id = posición).
# El id 0 es la "supercategoría" que añade Roboflow y no se usa.
CLASS_NAMES = [
    "Reciclaje-en-clase",
    "envases",
    "papel",
    "papelera_amarilla",
    "papelera_azul",
    "papelera_negra",
    "resto",
]

# Las tres papeleras del aula
BINS = {
    "envases": {"nombre": "Amarilla · Envases", "color": "#f5c518", "icono": "🧴"},
    "papel":   {"nombre": "Azul · Papel",       "color": "#2f7fe0", "icono": "📄"},
    "resto":   {"nombre": "Negra · Resto",      "color": "#9aa0a6", "icono": "🗑️"},
}

# Clase de residuo -> papelera donde DEBERÍA ir
CLASS_TO_BIN = {
    "envases": "envases",
    "papel": "papel",
    "resto": "resto",
}

# Clases que son la propia papelera -> qué papelera es
BIN_CLASSES = {
    "papelera_amarilla": "envases",
    "papelera_azul": "papel",
    "papelera_negra": "resto",
}

# Umbral de confianza por defecto (se puede cambiar desde la web)
DEFAULT_CONF = 0.45

# Modo automático: qué parte de la caja del residuo tiene que estar dentro
# de la caja de una papelera para considerar que está "dentro" de ella.
MIN_OVERLAP = 0.25
