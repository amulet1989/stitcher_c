# Inventory Stitcher 🚀

Este proyecto realiza un stitching (unión) vertical ultrarrápido de imágenes de dos cámaras sincronizadas, diseñado para aplicaciones de inventario en tiempo real.

Utiliza una arquitectura híbrida para un rendimiento máximo: un núcleo de C++ acelerado por GPU para el procesamiento de imágenes, orquestado por un microservicio de Python que gestiona la comunicación con Redis.

## 🛠️ Flujo de Trabajo
El sistema opera en tres fases principales:

 - Compilación: El código C++ se compila en un módulo de Python (.so) de alto rendimiento.

- Calibración: Se ejecuta una función para analizar un par de imágenes de muestra. Este proceso calcula los parámetros geométricos (matriz de homografía y rectángulo de recorte) y los guarda en un archivo maps/homography.yml.

 - Ejecución: El microservicio de Python se inicia, carga los parámetros de calibración y comienza a procesar frames desde Redis en un bucle continuo, utilizando el módulo de C++ para acelerar el trabajo.

## Entorno de Desarrollo

Este proyecto está configurado para ejecutarse dentro de un contenedor de desarrollo (Dev Container) usando Docker y VS Code, lo que garantiza un entorno consistente y con todas las dependencias necesarias.

**Requisitos Previos:**
* NVIDIA Driver 550+ en el sistema anfitrión (Ubuntu).
* Docker y la [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) instaladas.

## Estructura:
```
stitcher_c/
├── .devcontainer/
│   └── devcontainer.json
├── calibration/
│   ├── top_image.jpg
│   └── bottom_image.jpg
├── data/
│   ├── ... (imágenes de prueba)
├── maps/
│   └── homography.yml
├── src/
│   ├── main.py                     <-- NUEVO: Orquestador en Python
│   └── stitcher_cpp.cpp            <-- RENOMBRADO y MODIFICADO
├── build/
│   └── .gitkeep
├── CMakeLists.txt                  <-- MODIFICADO para pybind11
├── Dockerfile                      <-- MODIFICADO para pybind11
└── README.md                       <-- MODIFICADO
```

## 🛠️ Pasos para la Ejecución

### 1. Iniciar el Entorno de Desarrollo
1.  Clona este repositorio.
2.  Abre la carpeta del proyecto en VS Code.
3.  VS Code detectará el `.devcontainer` y te ofrecerá reabrir el proyecto en un contenedor. Haz clic en **"Reopen in Container"**.
4.  La primera vez, la construcción de la imagen de Docker tomará varios minutos, ya que compilará OpenCV desde el código fuente.

### 2. Compilar los Programas
Una vez dentro del contenedor, abre una terminal en VS Code y ejecuta:

```bash
cmake -S . -B build
cmake --build build -j$(nproc)
```

Esto no creará ejecutables, sino un módulo (stitcher_cpp.*.so) en la carpeta build/, que nuestro script de Python podrá importar.

### 3. Fase de Calibración (Offline)
 - Coloca tus dos imágenes de calibración en la carpeta calibration/ (ej. top_image.jpg y bottom_image.jpg).

 - Antes de ejecutar el servicio, necesitas generar el archivo de calibración homography.yml.

 - Prepara las Imágenes: Asegúrate de que tus imágenes de calibración (top_image.jpg y bottom_image.jpg) estén en la carpeta calibration/.

Ejecuta la Calibración: Copia el módulo compilado a la carpeta src y luego ejecuta la función de calibración con Python:

```bash

# Copia el módulo para que Python pueda encontrarlo
cp build/stitcher_cpp.*.so src/

# Ejecuta la función de calibración
python3 -c "import stitcher_cpp; stitcher_cpp.generate_calibration('calibration/top_image.jpg', 'calibration/bottom_image.jpg', 'maps/homography.yml')"
```

Si todo va bien, verás el mensaje "Calibración completada" y se creará el archivo maps/homography.yml.

### 4. Fase de Stitching (Real-Time)
Para probar el sistema de extremo a extremo, necesitarás dos terminales dentro de VS Code.

En la Terminal 1 - Inicia el Microservicio de Stitching:

```Bash

python3 src/main.py
```
El servicio se iniciará y esperará frames en Redis.

En la Terminal 2 - Inicia el Script de Prueba:
Este script simulará las cámaras y medirá el rendimiento.

```Bash

# Primero, instala las dependencias de prueba
pip install -r requirements_test.txt

# Ejecuta el test
python3 run_test.py
```
Verás en tiempo real la latencia y los FPS del sistema completo. Para detener la prueba, presiona Ctrl+C.

El programa cargará los mapas, unirá las imágenes de prueba usando la GPU y guardará el resultado como stitched_result.jpg. Imprimirá en la consola el tiempo que tardó la operación de stitching.

## Integracion en docker compose

```Bash
services:
  # ... (tus otros servicios: redis, mongodb, etc.)

  stitcher:
    # Perfil para ejecutar este servicio
    profiles:
      - indev
    build:
      # Apunta al directorio de nuestro nuevo servicio
      context: ./stitcher_c 
      # Apunta a nuestro Dockerfile de producción
      dockerfile: dockerization/Dockerfile
    
    # Monta los volúmenes para la calibración y los mapas persistentes
    volumes:
      - ./stitcher_c/calibration:/app/calibration
      - ./stitcher_c/maps:/app/maps
      - ./stitcher_c/config:/app/config:ro

    # Configuración de red (host mode para fácil acceso a Redis)
    network_mode: "host"
    restart: unless-stopped
    
    # --- IMPORTANTE: Configuración para acceso a la GPU ---
    runtime: nvidia
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    
    # Variables de entorno
    environment:
      # Asegura que Python muestre los logs inmediatamente
      - PYTHONUNBUFFERED=1 
      # El script de python usará esta variable para conectarse a Redis en modo host
      - REDIS_HOST=localhost 

    # Depende de que Redis esté iniciado
    depends_on:
      - redis
      # - gateway-cam0
      # - gateway-cam1

  # ... (el resto de tus servicios)
  ```