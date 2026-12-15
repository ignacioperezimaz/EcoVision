# EcoVisión · Reciclaje en clase

Interfaz web del proyecto: a partir de una **foto**, un **vídeo** o la **webcam**, el modelo detecta
los residuos (`envases`, `papel`, `resto`) y las papeleras (`papelera_amarilla`, `papelera_azul`,
`papelera_negra`) y dice si cada residuo está en la papelera correcta.

> **Ojo:** nuestro `weights.pt` es un **RF-DETR Nano** (entrenado en Roboflow), no un YOLO de
> Ultralytics. Por eso la app usa la librería `rfdetr` y no `ultralytics`.

## Puesta en marcha

```bash
pip install -r requirements.txt       # instala rfdetr (trae PyTorch), flask, pillow
# poned weights.pt en esta carpeta (si se llama distinto, coge el primer .pt que encuentre)
python app.py
```

Abrid **http://localhost:5000**. La primera vez tarda un poco en cargar el modelo.

## Cómo decide si está bien o mal

| Residuo   | Papelera correcta        |
|-----------|--------------------------|
| envases   | 🟨 amarilla               |
| papel     | 🟦 azul                   |
| resto     | ⬛ negra                  |

- **Automático** (por defecto): el modelo localiza las papeleras y mira dentro de cuál cae cada
  residuo (si su caja se solapa con la de la papelera; si no, toma la más cercana).
- **Manual**: si la foto es de cerca y no se ve la papelera, elegís a mano cuál estáis grabando.

Colores de las cajas: 🟩 bien · 🟥 papelera equivocada · 🟨 no se puede comprobar.

## Para la presentación

- Abajo hay una galería con las fotos de **test** y **valid** del dataset: un clic y se analizan.
  Buenas para enseñar: `valid_17` (2 residuos mal tirados en la azul), `test_03` / `valid_11`
  (las 3 papeleras detectadas) y `test_07` (muchos papeles a la vez).
- **Guardar en historial / Capturar** va acumulando el % de acierto de la sesión.
- Modo **Cámara**: apuntad la webcam a las papeleras de clase y lo analiza en directo.

## Archivos

```
app.py               servidor Flask + inferencia RF-DETR
config.py            clases, papeleras y umbrales (ya configurado para vuestro dataset)
templates/index.html interfaz
static/ejemplos/     fotos de test/valid del dataset
```

## Notas

- En CPU tarda ~0,3 s por imagen; la cámara va a unos 2-3 fps (con GPU, tiempo real).
- La cámara del navegador solo funciona en `localhost` (o con HTTPS, p. ej. `ngrok http 5000`).
- Si re-entrenáis en Roboflow con otras clases, cambiad `CLASS_NAMES` en `config.py`
  (en el mismo orden que el `_annotations.coco.json`).
