# ======================================================================
# ETAPA 1: Builder - Compila el módulo C++ con todas las dependencias
# ======================================================================
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04 as builder

# Instalar dependencias de compilación
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    wget unzip python3-pip python3-dev build-essential \
    cmake git libgtk2.0-dev pkg-config libavcodec-dev \
    libavformat-dev libswscale-dev libtbb-dev libjpeg-dev \
    libpng-dev libtiff-dev libdc1394-dev \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install numpy==1.24.4

# Descargar y compilar OpenCV y sus módulos contrib
ENV OPENCV_VERSION=4.10.0
RUN wget https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip && \
    unzip ${OPENCV_VERSION}.zip && rm ${OPENCV_VERSION}.zip && mv opencv-${OPENCV_VERSION} opencv
RUN wget https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.zip && \
    unzip ${OPENCV_VERSION}.zip && rm ${OPENCV_VERSION}.zip && mv opencv_contrib-${OPENCV_VERSION} opencv_contrib

WORKDIR /opencv/build
# NOTA: Asegúrate de que la arquitectura "8.6" sea la correcta para la GPU de producción.
RUN cmake \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_INSTALL_PREFIX=/usr/local \
    -D WITH_CUDA=ON \
    -D WITH_CUDNN=ON \
    -D OPENCV_DNN_CUDA=ON \
    -D CUDA_ARCH_BIN="8.6" \
    -D WITH_TBB=ON \
    -D OPENCV_EXTRA_MODULES_PATH=/opencv_contrib/modules \
    -D OPENCV_ENABLE_NONFREE=ON \
    -D BUILD_EXAMPLES=OFF -D BUILD_TESTS=OFF -D BUILD_PERF_TESTS=OFF \
    -D BUILD_opencv_python3=ON \
    -D PYTHON3_EXECUTABLE=$(which python3) \
    .. && \
    make -j$(nproc) && make install && ldconfig

# Ahora, compila nuestro módulo de C++
WORKDIR /app
COPY ./src/stitcher_cpp.cpp ./src/
COPY ./CMakeLists.txt ./
RUN cmake -S . -B build && cmake --build build -j$(nproc)

# ======================================================================
# ETAPA 2: Deploy - La imagen final y ligera que irá a producción
# ======================================================================
# <-- CAMBIO CLAVE: Usamos una imagen base de runtime de CUDA en lugar de python-slim.
# Esta imagen ya contiene todas las librerías CUDA necesarias (como libnppc.so.11).
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive

# Instalar Python, Pip y TODAS las dependencias de runtime necesarias
RUN apt-get update && apt-get install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y \
    python3.8 \
    python3-pip \
    libgomp1 \
    libtbb2 \
    libjpeg-turbo8 \
    libpng16-16 \
    libtiff5 \
    libavcodec58 \
    libavformat58 \
    libswscale5 \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Instalar dependencias de Python
# Nota: Usamos opencv-python-headless como decidiste.
RUN pip3 install --no-cache-dir redis==6.1.1 numpy==1.24.4 opencv-python-headless==4.10.0.84

WORKDIR /app

# Copiar el script de Python y el entrypoint
COPY ./src/main.py .
COPY ./dockerization/entrypoint.sh .
RUN chmod +x entrypoint.sh

# --- Copiar artefactos de la etapa de construcción ---
# 1. El módulo C++ compilado (que depende de CUDA)
COPY --from=builder /app/build/stitcher_cpp.*.so .

# 2. Las librerías de OpenCV y TBB compiladas
COPY --from=builder /usr/local/lib/libopencv_*.so* /usr/local/lib/
COPY --from=builder /usr/lib/x86_64-linux-gnu/libtbb.so* /usr/local/lib/

# 3. <-- NUEVO: Copiar el binding de Python de OpenCV
COPY --from=builder /usr/local/lib/python3.8/dist-packages/cv2.*.so /usr/local/lib/python3.8/site-packages/

# 4. Actualizar el caché del enlazador dinámico. ¡Sigue siendo importante!
RUN ldconfig

# Crear directorios para calibración y mapas
RUN mkdir -p /app/calibration && mkdir -p /app/maps

# Ejecutar el script de inicio
ENTRYPOINT ["/app/entrypoint.sh"]