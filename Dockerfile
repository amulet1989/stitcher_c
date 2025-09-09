# Usar una imagen base con CUDA y cuDNN que sabemos que funciona
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04

# Establecer variables de entorno para evitar interacciones interactivas
ENV DEBIAN_FRONTEND=noninteractive

# Instalar dependencias del sistema.
# CAMBIO: Añadir wget y unzip para poder descargar los fuentes de OpenCV
RUN apt-get update && apt-get install -y \
    wget \
    unzip \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    libgtk2.0-dev \
    pkg-config \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libtbb-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libdc1394-dev \
    libgl1-mesa-glx \
    redis-tools \
    pybind11-dev \
    && rm -rf /var/lib/apt/lists/*

# Instalar una versión de NumPy compatible
RUN pip3 install numpy==1.24.4 redis==6.1.1

# Establecer la versión de OpenCV que queremos compilar
ENV OPENCV_VERSION=4.10.0

# Descargar y compilar OpenCV y sus módulos contrib
RUN wget https://github.com/opencv/opencv/archive/${OPENCV_VERSION}.zip && \
    unzip ${OPENCV_VERSION}.zip && \
    rm ${OPENCV_VERSION}.zip && \
    mv opencv-${OPENCV_VERSION} opencv

RUN wget https://github.com/opencv/opencv_contrib/archive/${OPENCV_VERSION}.zip && \
    unzip ${OPENCV_VERSION}.zip && \
    rm ${OPENCV_VERSION}.zip && \
    mv opencv_contrib-${OPENCV_VERSION} opencv_contrib && \
    cd /opencv && \
    mkdir build && cd build && \
    cmake \
        -D CMAKE_BUILD_TYPE=Release \
        -D CMAKE_INSTALL_PREFIX=/usr/local \
        -D WITH_CUDA=ON \
        -D WITH_CUDNN=ON \
        -D OPENCV_DNN_CUDA=ON \
        -D CUDA_ARCH_BIN="8.6" \
        -D WITH_TBB=ON \
        -D WITH_OPENGL=ON \
        -D WITH_GTK=ON \
        -D OPENCV_EXTRA_MODULES_PATH=/opencv_contrib/modules \
        -D OPENCV_ENABLE_NONFREE=ON \
        -D BUILD_EXAMPLES=OFF \
        -D BUILD_TESTS=OFF \
        -D BUILD_PERF_TESTS=OFF \
        -D BUILD_opencv_python3=ON \
        -D PYTHON3_EXECUTABLE=/usr/bin/python3 \
        -D PYTHON3_PACKAGES_PATH=/usr/lib/python3/dist-packages \
        -D PYTHON3_NUMPY_INCLUDE_DIRS=/usr/local/lib/python3.8/dist-packages/numpy/core/include \
        .. && \
    make -j4 && \
    make install && \
    ldconfig && \
    rm -rf /opencv /opencv_contrib

# Establecer el directorio de trabajo final para tu proyecto
WORKDIR /workspaces/stitcher_c