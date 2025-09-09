#include <iostream>
#include <vector>
#include <string>
#include "opencv2/opencv.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/cudawarping.hpp"
#include "opencv2/cudaarithm.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// Convierte una imagen del formato cv::Mat de C++ al formato numpy.ndarray de Python
py::array mat_to_nparray(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array();
    }
    // Crea un py::array del tamaño correcto. pybind11 gestionará la memoria.
    py::array_t<unsigned char> arr({mat.rows, mat.cols, mat.channels()});
    
    // Obtiene un puntero a la memoria del nuevo array de NumPy
    py::buffer_info buf = arr.request();
    unsigned char* ptr = static_cast<unsigned char*>(buf.ptr);

    // Copia los datos de la cv::Mat al array de NumPy
    memcpy(ptr, mat.data, mat.total() * mat.elemSize());
    
    return arr;
}

// Convierte py::array (NumPy en Python) a cv::Mat (C++)
cv::Mat nparray_to_mat(py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& arr) {
    py::buffer_info buf = arr.request();
    if (buf.ndim != 3)
        throw std::runtime_error("El array de NumPy debe ser de 3 dimensiones (alto, ancho, canales)");
    // Crea una cv::Mat que apunta a los datos de NumPy, sin copiarlos.
    return cv::Mat(buf.shape[0], buf.shape[1], CV_8UC3, (unsigned char*)buf.ptr);
}


class Stitcher {
public:
    // ========================================================================
    // CONSTRUCCIÓN E INICIALIZACIÓN
    // ========================================================================
    // Al crear un objeto Stitcher, se carga inmediatamente la calibración desde el archivo .yml 
    Stitcher(const std::string& homography_path) : config_path(homography_path) {
        if (!reload_calibration()) {
            throw std::runtime_error("Fallo en la carga inicial de la calibración desde: " + homography_path);
        }
    }
    
    // Recalibración en caliente, Lee el archivo de configuración .yml y actualiza H y crop_box
    bool reload_calibration() {
        cv::FileStorage fs(config_path, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            std::cerr << "ADVERTENCIA: No se pudo cargar el archivo de homografía: " << config_path << std::endl;
            return false;
        }
        fs["H"] >> H_cpu;
        fs["crop_box_x"] >> crop_box.x;
        fs["crop_box_y"] >> crop_box.y;
        fs["crop_box_width"] >> crop_box.width;
        fs["crop_box_height"] >> crop_box.height;
        fs.release();

        if (H_cpu.empty() || crop_box.width <= 0 || crop_box.height <= 0) {
            std::cerr << "ADVERTENCIA: El archivo de calibración está corrupto o incompleto." << std::endl;
            return false;
        }
        std::cout << "Calibración cargada/recargada exitosamente." << std::endl;
        return true;
    }

    // ========================================================================
    // PIPELINE DE STITCHING EN TIEMPO REAL (ACELERADO POR GPU)
    // ========================================================================
    // Función principal llamada desde Python. Recibe dos imágenes y devuelve
    // la imagen final unida, ejecutando todo el proceso en la GPU.

    py::array stitch(py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& top_arr, 
        py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& bottom_arr,
        int blend_height = 50, // Valor por defecto
        int v_offset = 0       // Valor por defecto
        ) {
        // Convierte los arrays de NumPy de Python a matrices de OpenCV (CPU).
        cv::Mat top_img_cpu = nparray_to_mat(top_arr);
        cv::Mat bottom_img_cpu = nparray_to_mat(bottom_arr);

        // Sube las imágenes desde la memoria RAM (CPU) a la VRAM (GPU).
        cv::cuda::GpuMat top_img_gpu, bottom_img_gpu;
        top_img_gpu.upload(top_img_cpu);
        bottom_img_gpu.upload(bottom_img_cpu);

        // Deformación de Perspectiva (Warping) en GPU ---
        // Prepara un lienzo virtual de gran tamaño para la imagen deformada.
        cv::Size final_size(top_img_cpu.cols, top_img_cpu.rows + bottom_img_cpu.rows);

        // Aplicar el v_offset a la homografía
        cv::Mat T = (cv::Mat_<double>(3,3) << 1, 0, 0, 0, 1, v_offset, 0, 0, 1);
        cv::Mat H_shifted = T * H_cpu;

        // Aplica la transformación de homografía (H) a la imagen inferior en GPU
        cv::cuda::GpuMat warped_bottom_gpu;
        cv::cuda::warpPerspective(bottom_img_gpu, warped_bottom_gpu, H_shifted, final_size);

        // Composición de Imágenes en GPU ---
        // Toma el lienzo con la imagen inferior deformada y "pega" la imagen superior
        cv::Rect top_roi(0, 0, top_img_gpu.cols, top_img_gpu.rows);
        top_img_gpu.copyTo(warped_bottom_gpu(top_roi));

        // Mezcla Suave (Blending) en GPU ---
        // Fusiona suavemente la zona de solapamiento para eliminar la costura.
        const int BLEND_HEIGHT = blend_height;
        int overlap_start = top_img_gpu.rows - BLEND_HEIGHT;
        if (overlap_start > 0 && BLEND_HEIGHT > 1) {
            // Define la región exacta donde las dos imágenes se solapan.
            cv::Rect overlap_roi(0, overlap_start, top_img_gpu.cols, BLEND_HEIGHT);

            // Crea "vistas" de las regiones de solapamiento sin copiar datos.
            cv::cuda::GpuMat top_overlap = top_img_gpu(overlap_roi);
            cv::cuda::GpuMat bottom_overlap_view = warped_bottom_gpu(overlap_roi);

            // Realiza una mezcla ponderada (50/50) directamente en la GPU.
            cv::cuda::addWeighted(top_overlap, 0.5, bottom_overlap_view, 0.5, 0.0, bottom_overlap_view);
        }
        
        // Recorte Final en GPU ---
        // Aplica el rectángulo de recorte pre-calculado para eliminar los bordes negros
        cv::cuda::GpuMat final_gpu = warped_bottom_gpu(crop_box);

        // Descarga la imagen final y recortada desde la VRAM (GPU) a la RAM (CPU).
        cv::Mat final_cpu;
        final_gpu.download(final_cpu);
        
        // Convierte la matriz de OpenCV (CPU) a un array de NumPy para devolver a Python.
        return mat_to_nparray(final_cpu);
    }


    // ========================================================================
    // TRANSFORMACIÓN DE BBOX
    // ========================================================================
    // Convierte las coordenadas de un BBox de una de las cámaras originales
    // al sistema de coordenadas de la imagen final unida y recortada.
    std::vector<int> transform_bbox(const std::vector<int>& bbox, int cam_index) {
        if (bbox.size() != 4) throw std::runtime_error("El BBox debe tener 4 elementos.");

        // BBox de la Cámara Superior (cam0) ---
        // Como la cámara superior es la referencia, la transformación
        // es solo una traslación basada en el recorte final.
        if (cam_index == 0) {
            return { bbox[0] - crop_box.x, bbox[1] - crop_box.y, bbox[2] - crop_box.x, bbox[3] - crop_box.y };
        } 
        // BBox de la Cámara Inferior (cam1) ---
        // Este BBox necesita ser deformado usando la homografía (H) y luego
        // trasladado según el recorte final.
        else {
            // Extrae las 4 esquinas del BBox.
            std::vector<cv::Point2f> points(4);
            points[0] = cv::Point2f(bbox[0], bbox[1]);
            points[1] = cv::Point2f(bbox[2], bbox[1]);
            points[2] = cv::Point2f(bbox[2], bbox[3]);
            points[3] = cv::Point2f(bbox[0], bbox[3]);

            // Aplica la transformación de perspectiva a las esquinas.
            std::vector<cv::Point2f> transformed_points;
            cv::perspectiveTransform(points, transformed_points, H_cpu);
            
            // Calcula el nuevo rectángulo delimitador a partir de las esquinas deformadas.
            float x_min = std::min({transformed_points[0].x, transformed_points[1].x, transformed_points[2].x, transformed_points[3].x});
            float y_min = std::min({transformed_points[0].y, transformed_points[1].y, transformed_points[2].y, transformed_points[3].y});
            float x_max = std::max({transformed_points[0].x, transformed_points[1].x, transformed_points[2].x, transformed_points[3].x});
            float y_max = std::max({transformed_points[0].y, transformed_points[1].y, transformed_points[2].y, transformed_points[3].y});

            // Aplica la traslación final del recorte.
            return { (int)(x_min - crop_box.x), (int)(y_min - crop_box.y), (int)(x_max - crop_box.x), (int)(y_max - crop_box.y) };
        }
    }

    // ========================================================================
    // Generación de Calibración (Homografía + Crop Box)
    // ========================================================================
    // Función estática para generar un nuevo archivo de calibración
    // a partir de dos imágenes de calibración (top y bottom).
    // Esta función puede ser llamada directamente desde Python.
    static bool generate_calibration(const std::string& top_img_path, const std::string& bottom_img_path, const std::string& output_path) {
        std::cout << "Iniciando nueva calibración..." << std::endl;
        cv::Mat top_img = cv::imread(top_img_path);
        cv::Mat bottom_img = cv::imread(bottom_img_path);

        if (top_img.empty() || bottom_img.empty()) {
            std::cerr << "Error: No se pudieron cargar las nuevas imágenes de calibración." << std::endl;
            return false;
        }

        // 1. Detección de características SIFT
        cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
        std::vector<cv::KeyPoint> kp_top, kp_bottom;
        cv::Mat des_top, des_bottom;
        sift->detectAndCompute(top_img, cv::noArray(), kp_top, des_top);
        sift->detectAndCompute(bottom_img, cv::noArray(), kp_bottom, des_bottom);

        // 2. Emparejamiento de características (bottom -> top)
        cv::Ptr<cv::BFMatcher> matcher = cv::BFMatcher::create(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> knn_matches;
        matcher->knnMatch(des_bottom, des_top, knn_matches, 2);

        // 3. Filtrado de buenos emparejamientos (Lowe's Ratio Test)
        std::vector<cv::DMatch> good_matches;
        for (const auto& match_pair : knn_matches) {
            if (match_pair.size() == 2 && match_pair[0].distance < 0.75 * match_pair[1].distance) {
                good_matches.push_back(match_pair[0]);
            }
        }
        
        if (good_matches.size() < 10) {
            std::cerr << "Calibración fallida: No hay suficientes emparejamientos: " << good_matches.size() << std::endl;
            return false;
        }

        // 4. Extraer puntos y calcular la Homografía
        std::vector<cv::Point2f> bottom_pts, top_pts;
        for (const auto& match : good_matches) {
            bottom_pts.push_back(kp_bottom[match.queryIdx].pt);
            top_pts.push_back(kp_top[match.trainIdx].pt);
        }
        
        // 5. H transforma puntos de la imagen inferior (bottom) a la superior (top)
        cv::Mat H = cv::findHomography(bottom_pts, top_pts, cv::RANSAC, 5.0);

        // 6. Calcular automatiocamente el crop_box simulando un stitching simple
        cv::Mat warped_bottom, stitched_img;
        cv::Size final_size(top_img.cols, top_img.rows + bottom_img.rows);
        cv::warpPerspective(bottom_img, warped_bottom, H, final_size);
        
        stitched_img = warped_bottom.clone();
        top_img.copyTo(stitched_img(cv::Rect(0, 0, top_img.cols, top_img.rows)));

        cv::Mat gray;
        std::vector<cv::Point> non_zero_coords;
        cv::cvtColor(stitched_img, gray, cv::COLOR_BGR2GRAY);
        cv::findNonZero(gray, non_zero_coords);
        cv::Rect crop_box = cv::boundingRect(non_zero_coords);

        // 7. Guardar la Matriz H y el crop_box en un archivo YAML
        cv::FileStorage fs(output_path, cv::FileStorage::WRITE);
        fs << "H" << H;
        fs << "crop_box_x" << crop_box.x;
        fs << "crop_box_y" << crop_box.y;
        fs << "crop_box_width" << crop_box.width;
        fs << "crop_box_height" << crop_box.height;
        fs.release();

        std::cout << "Calibración completada y guardada en: " << output_path << std::endl;
        return true;
    }

    // Añade esta nueva función DENTRO de la clase Stitcher
    static bool generate_calibration_from_data(
        py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& top_arr, 
        py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& bottom_arr, 
        const std::string& output_path
    ) {
        std::cout << "Iniciando nueva calibración desde datos en memoria..." << std::endl;
        // Convierte los NumPy arrays a cv::Mat
        cv::Mat top_img = nparray_to_mat(top_arr);
        cv::Mat bottom_img = nparray_to_mat(bottom_arr);

        if (top_img.empty() || bottom_img.empty()) {
            std::cerr << "Error: Una o ambas imágenes de calibración están vacías." << std::endl;
            return false;
        }
        // 1. Detección de características SIFT
        cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
        std::vector<cv::KeyPoint> kp_top, kp_bottom;
        cv::Mat des_top, des_bottom;
        sift->detectAndCompute(top_img, cv::noArray(), kp_top, des_top);
        sift->detectAndCompute(bottom_img, cv::noArray(), kp_bottom, des_bottom);

        // 2. Emparejamiento de características (bottom -> top)
        cv::Ptr<cv::BFMatcher> matcher = cv::BFMatcher::create(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> knn_matches;
        matcher->knnMatch(des_bottom, des_top, knn_matches, 2);

        // 3. Filtrado de buenos emparejamientos (Lowe's Ratio Test)
        std::vector<cv::DMatch> good_matches;
        for (const auto& match_pair : knn_matches) {
            if (match_pair.size() == 2 && match_pair[0].distance < 0.75 * match_pair[1].distance) {
                good_matches.push_back(match_pair[0]);
            }
        }
        
        if (good_matches.size() < 10) {
            std::cerr << "Calibración fallida: No hay suficientes emparejamientos: " << good_matches.size() << std::endl;
            return false;
        }

        // 4. Extraer puntos y calcular la Homografía
        std::vector<cv::Point2f> bottom_pts, top_pts;
        for (const auto& match : good_matches) {
            bottom_pts.push_back(kp_bottom[match.queryIdx].pt);
            top_pts.push_back(kp_top[match.trainIdx].pt);
        }
        
        // 5. H transforma puntos de la imagen inferior (bottom) a la superior (top)
        cv::Mat H = cv::findHomography(bottom_pts, top_pts, cv::RANSAC, 5.0);

        // 6. Calcular automatiocamente el crop_box simulando un stitching simple
        cv::Mat warped_bottom, stitched_img;
        cv::Size final_size(top_img.cols, top_img.rows + bottom_img.rows);
        cv::warpPerspective(bottom_img, warped_bottom, H, final_size);
        
        stitched_img = warped_bottom.clone();
        top_img.copyTo(stitched_img(cv::Rect(0, 0, top_img.cols, top_img.rows)));

        cv::Mat gray;
        std::vector<cv::Point> non_zero_coords;
        cv::cvtColor(stitched_img, gray, cv::COLOR_BGR2GRAY);
        cv::findNonZero(gray, non_zero_coords);
        cv::Rect crop_box = cv::boundingRect(non_zero_coords);

        // 7. Guardar la Matriz H y el crop_box en un archivo YAML
        cv::FileStorage fs(output_path, cv::FileStorage::WRITE);
        fs << "H" << H;
        fs << "crop_box_x" << crop_box.x;
        fs << "crop_box_y" << crop_box.y;
        fs << "crop_box_width" << crop_box.width;
        fs << "crop_box_height" << crop_box.height;
        fs.release();

        std::cout << "Calibración completada y guardada en: " << output_path << std::endl;
        return true;
    }

private:
    std::string config_path;
    cv::Mat H_cpu;
    cv::Rect crop_box;
};

// --- Definición del Módulo de Python ---
PYBIND11_MODULE(stitcher_cpp, m) {
    m.doc() = "Módulo de C++ para stitching de imágenes acelerado por GPU";
    m.def("generate_calibration", &Stitcher::generate_calibration, "Genera y guarda los parámetros de calibración desde imágenes.");
    // ¡NUEVA FUNCIÓN! que usa datos de imagen
    m.def("generate_calibration_from_data", &Stitcher::generate_calibration_from_data, "Genera calibración desde arrays de NumPy.");

    py::class_<Stitcher>(m, "Stitcher")
        .def(py::init<const std::string&>())
        .def("stitch", &Stitcher::stitch, "Une dos imágenes (NumPy arrays) y devuelve el resultado.",
            py::arg("top_arr"),
            py::arg("bottom_arr"),
            py::arg("blend_height") = 50,
            py::arg("v_offset") = 0
        )
        .def("transform_bbox", &Stitcher::transform_bbox, "Transforma un BBox al sistema de coordenadas de la imagen unida.")
        .def("reload_calibration", &Stitcher::reload_calibration, "Recarga los parámetros de calibración desde el archivo de configuración.");
}