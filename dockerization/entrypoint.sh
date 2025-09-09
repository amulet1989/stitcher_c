#!/bin/bash

# Define las rutas de los archivos
CALIBRATION_DIR="/app/calibration"
MAPS_DIR="/app/maps"
HOMOGRAPHY_FILE="$MAPS_DIR/homography.yml"
TOP_IMG="$CALIBRATION_DIR/top_image.jpg"
BOTTOM_IMG="$CALIBRATION_DIR/bottom_image.jpg"

# Si el archivo de homografía no existe, pero las imágenes de calibración sí,
# se ejecuta la calibración automáticamente al iniciar.
if [ ! -f "$HOMOGRAPHY_FILE" ] && [ -f "$TOP_IMG" ] && [ -f "$BOTTOM_IMG" ]; then
    echo "El archivo de calibración no existe. Ejecutando calibración inicial..."
    python3 -c "import stitcher_cpp; stitcher_cpp.generate_calibration('$TOP_IMG', '$BOTTOM_IMG', '$HOMOGRAPHY_FILE')"
    if [ $? -eq 0 ]; then
        echo "Calibración inicial completada exitosamente."
    else
        echo "ERROR: La calibración inicial ha fallado. El servicio no puede continuar."
        exit 1
    fi
else
    echo "Usando archivo de calibración existente o esperando recalibración manual."
fi

# Inicia el microservicio principal de Python
echo "Iniciando microservicio de stitching..."
exec python3 /app/main.py