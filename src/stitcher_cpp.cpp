#include <iostream>
#include <vector>
#include <string>
#include <mutex>

#include "opencv2/opencv.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/cudawarping.hpp"
#include "opencv2/cudaarithm.hpp"
#include "opencv2/cudaimgproc.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

namespace py = pybind11;

// ========================================================================
// MODIFICADO: Convierte una imagen del formato cv::Mat de C++ a NumPy
// ========================================================================
py::array mat_to_nparray(const cv::Mat& mat) {
    if (mat.empty()) {
        return py::array();
    }
    // Crea un py::array con la forma correcta (2D para gris, 3D para color)
    std::vector<ssize_t> shape = {mat.rows, mat.cols};
    if (mat.channels() > 1) {
        shape.push_back(mat.channels());
    }

    py::array_t<unsigned char> arr(shape);
    py::buffer_info buf = arr.request();
    unsigned char* ptr = static_cast<unsigned char*>(buf.ptr);
    memcpy(ptr, mat.data, mat.total() * mat.elemSize());
    return arr;
}

// ========================================================================
// MODIFICADO: Convierte py::array (NumPy) a cv::Mat (C++)
// ========================================================================
cv::Mat nparray_to_mat(py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& arr) {
    py::buffer_info buf = arr.request();
    int type;
    // Detecta automáticamente si la imagen es de 1 canal (gris) o 3 (color)
    if (buf.ndim == 2) {
        type = CV_8UC1; // Escala de grises
    } else if (buf.ndim == 3) {
        type = CV_8UC3; // Color
    } else {
        throw std::runtime_error("El array de NumPy debe ser de 2 o 3 dimensiones");
    }
    // Crea una cv::Mat que apunta a los datos de NumPy, sin copiarlos.
    return cv::Mat(buf.shape[0], buf.shape[1], type, (unsigned char*)buf.ptr);
}


class Stitcher {
private:
    // Función auxiliar de rotación en CPU (para calibración)
    static void rotate_image(cv::Mat& img, int rotation_code) {
        if (rotation_code == -1) return; // Sin rotación
        cv::RotateFlags rotate_flag;
        if (rotation_code == 0) rotate_flag = cv::ROTATE_90_CLOCKWISE;
        else if (rotation_code == 1) rotate_flag = cv::ROTATE_180;
        else if (rotation_code == 2) rotate_flag = cv::ROTATE_90_COUNTERCLOCKWISE;
        else return; // Código inválido
        cv::rotate(img, img, rotate_flag);
    }

    // ========================================================================
    // MODIFICADO: Función de rotación en GPU, ahora consciente de los canales
    // ========================================================================
    static void rotate_image_gpu(cv::cuda::GpuMat& img, int rotation_code) {
        if (rotation_code == -1) return;

        // La conversión a 4 canales solo es necesaria para imágenes a color
        // y para las rotaciones de 90 grados que usan 'transpose'.
        bool requires_bgra_conversion = (img.channels() == 3) && (rotation_code == 0 || rotation_code == 2);

        if (rotation_code == 0) { // ROTATE_90_CLOCKWISE
            if (requires_bgra_conversion) cv::cuda::cvtColor(img, img, cv::COLOR_BGR2BGRA);

            cv::cuda::GpuMat temp;
            cv::cuda::transpose(img, temp);
            cv::cuda::flip(temp, img, 1);

            if (requires_bgra_conversion) cv::cuda::cvtColor(img, img, cv::COLOR_BGRA2BGR);

        } else if (rotation_code == 1) { // ROTATE_180
            // flip sí soporta 1 y 3 canales, no necesita conversión
            cv::cuda::flip(img, img, -1);

        } else if (rotation_code == 2) { // ROTATE_90_COUNTERCLOCKWISE
            if (requires_bgra_conversion) cv::cuda::cvtColor(img, img, cv::COLOR_BGR2BGRA);

            cv::cuda::GpuMat temp;
            cv::cuda::transpose(img, temp);
            cv::cuda::flip(temp, img, 0);

            if (requires_bgra_conversion) cv::cuda::cvtColor(img, img, cv::COLOR_BGRA2BGR);
        }
    }

public:
    // ========================================================================
    // MODIFICADO: El constructor ahora acepta un factor de escala
    // ========================================================================
    Stitcher(const std::string& homography_path, int top_rotation = -1, int bottom_rotation = -1, double scale_factor = 1.0)
        : config_path(homography_path),
          m_top_rotation(top_rotation),
          m_bottom_rotation(bottom_rotation),
          m_scale_factor(scale_factor) { // Guardar el factor de escala
        if (!reload_calibration()) {
            throw std::runtime_error("Fallo en la carga inicial de la calibración desde: " + homography_path);
        }
    }

    // Recalibración en caliente (no necesita cambios)
    bool reload_calibration() {
        //std::lock_guard<std::mutex> lock(stitcher_mutex); // Proteger acceso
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
    // MODIFICADO: El pipeline de stitching ahora incluye el escalado en GPU
    // ========================================================================
    py::array stitch(py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& top_arr,
                     py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& bottom_arr,
                     int blend_height = 50,
                     int v_offset = 0) {

        //std::lock_guard<std::mutex> lock(stitcher_mutex); // Proteger acceso

        // 1. Convertir NumPy a cv::Mat (ahora maneja gris y color)
        cv::Mat top_img_cpu = nparray_to_mat(top_arr);
        cv::Mat bottom_img_cpu = nparray_to_mat(bottom_arr);

        // 2. Subir a GPU
        cv::cuda::GpuMat top_img_gpu, bottom_img_gpu;
        top_img_gpu.upload(top_img_cpu);
        bottom_img_gpu.upload(bottom_img_cpu);

        // NUEVO: Escalado rápido en GPU si el factor es menor que 1.0
        if (m_scale_factor < 1.0 && m_scale_factor > 0.0) {
            cv::cuda::resize(top_img_gpu, top_img_gpu, cv::Size(), m_scale_factor, m_scale_factor, cv::INTER_LINEAR);
            cv::cuda::resize(bottom_img_gpu, bottom_img_gpu, cv::Size(), m_scale_factor, m_scale_factor, cv::INTER_LINEAR);
        }

        // 3. Rotar en GPU (ahora maneja gris y color)
        rotate_image_gpu(top_img_gpu, m_top_rotation);
        rotate_image_gpu(bottom_img_gpu, m_bottom_rotation);

        // El resto del pipeline funciona igual para gris y color
        cv::Size final_size(top_img_gpu.cols, top_img_gpu.rows + bottom_img_gpu.rows);
        cv::Mat T = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, v_offset, 0, 0, 1);
        cv::Mat H_shifted = T * H_cpu;

        cv::cuda::GpuMat warped_bottom_gpu;
        cv::cuda::warpPerspective(bottom_img_gpu, warped_bottom_gpu, H_shifted, final_size);

        cv::Rect top_roi(0, 0, top_img_gpu.cols, top_img_gpu.rows);
        top_img_gpu.copyTo(warped_bottom_gpu(top_roi));

        const int BLEND_HEIGHT = blend_height;
        int overlap_start = top_img_gpu.rows - BLEND_HEIGHT;
        if (overlap_start > 0 && BLEND_HEIGHT > 1) {
            cv::Rect overlap_roi(0, overlap_start, top_img_gpu.cols, BLEND_HEIGHT);
            cv::cuda::GpuMat top_overlap = top_img_gpu(overlap_roi);
            cv::cuda::GpuMat bottom_overlap_view = warped_bottom_gpu(overlap_roi);
            cv::cuda::addWeighted(top_overlap, 0.5, bottom_overlap_view, 0.5, 0.0, bottom_overlap_view);
        }

        cv::cuda::GpuMat final_gpu = warped_bottom_gpu(crop_box);
        cv::Mat final_cpu;
        final_gpu.download(final_cpu);

        // La conversión de salida ahora también es flexible
        return mat_to_nparray(final_cpu);
    }

    // ========================================================================
    // MODIFICADO: La transformación de BBox ahora considera el escalado
    // ========================================================================
    std::vector<int> transform_bbox(const std::vector<int>& bbox, int cam_index, int original_w, int original_h) {

        //std::lock_guard<std::mutex> lock(stitcher_mutex); // Proteger acceso

        if (bbox.size() != 4) throw std::runtime_error("El BBox debe tener 4 elementos.");

        std::vector<cv::Point2f> points(4);
        points[0] = cv::Point2f(bbox[0], bbox[1]);
        points[1] = cv::Point2f(bbox[2], bbox[1]);
        points[2] = cv::Point2f(bbox[2], bbox[3]);
        points[3] = cv::Point2f(bbox[0], bbox[3]);

        // NUEVO: Escalar las coordenadas del BBox ANTES de cualquier otra transformación
        if (m_scale_factor < 1.0 && m_scale_factor > 0.0) {
            for (auto& p : points) {
                p.x *= m_scale_factor;
                p.y *= m_scale_factor;
            }
            // Las dimensiones originales también deben escalarse para la rotación
            original_w = (int)(original_w * m_scale_factor);
            original_h = (int)(original_h * m_scale_factor);
        }

        int rotation_code = (cam_index == 0) ? m_top_rotation : m_bottom_rotation;

        if (rotation_code != -1) { /* ... lógica de rotación de puntos sin cambios ... */ }

        if (cam_index != 0) {
            cv::perspectiveTransform(points, points, H_cpu);
        }

        float x_min = std::min({points[0].x, points[1].x, points[2].x, points[3].x});
        float y_min = std::min({points[0].y, points[1].y, points[2].y, points[3].y});
        float x_max = std::max({points[0].x, points[1].x, points[2].x, points[3].x});
        float y_max = std::max({points[0].y, points[1].y, points[2].y, points[3].y});

        // El resultado está en el espacio de coordenadas de la imagen escalada
        return { (int)(x_min - crop_box.x), (int)(y_min - crop_box.y), (int)(x_max - crop_box.x), (int)(y_max - crop_box.y) };
    }

    // ========================================================================
    // MODIFICADO: Generación de Calibración
    // ========================================================================
    static bool generate_calibration_logic(cv::Mat& top_img, cv::Mat& bottom_img, const std::string& output_path, double scale_factor) {
        // NUEVO: Escalar imágenes en CPU si es necesario
        if (scale_factor < 1.0 && scale_factor > 0.0) {
            cv::resize(top_img, top_img, cv::Size(), scale_factor, scale_factor, cv::INTER_LINEAR);
            cv::resize(bottom_img, bottom_img, cv::Size(), scale_factor, scale_factor, cv::INTER_LINEAR);
        }
        // El algoritmo SIFT requiere imágenes de 1 solo canal (escala de grises)
        cv::Mat top_gray, bottom_gray;
        if (top_img.channels() == 3) {
            cv::cvtColor(top_img, top_gray, cv::COLOR_BGR2GRAY);
        } else {
            top_gray = top_img;
        }
        if (bottom_img.channels() == 3) {
            cv::cvtColor(bottom_img, bottom_gray, cv::COLOR_BGR2GRAY);
        } else {
            bottom_gray = bottom_img;
        }

        // 1. Detección de características SIFT (ahora sobre imágenes grises garantizadas)
        cv::Ptr<cv::SIFT> sift = cv::SIFT::create();
        std::vector<cv::KeyPoint> kp_top, kp_bottom;
        cv::Mat des_top, des_bottom;
        sift->detectAndCompute(top_gray, cv::noArray(), kp_top, des_top);
        sift->detectAndCompute(bottom_gray, cv::noArray(), kp_bottom, des_bottom);

        // ... (el resto de la lógica de matching y findHomography no cambia)
        cv::Ptr<cv::BFMatcher> matcher = cv::BFMatcher::create(cv::NORM_L2);
        std::vector<std::vector<cv::DMatch>> knn_matches;
        matcher->knnMatch(des_bottom, des_top, knn_matches, 2);
        std::vector<cv::DMatch> good_matches;
        for (const auto& match_pair : knn_matches) {
            if (match_pair.size() == 2 && match_pair[0].distance < 0.75 * match_pair[1].distance) {
                good_matches.push_back(match_pair[0]);
            }
        }
        if (good_matches.size() < 10) { /* error handling */ return false; }
        std::vector<cv::Point2f> bottom_pts, top_pts;
        for (const auto& match : good_matches) {
            bottom_pts.push_back(kp_bottom[match.queryIdx].pt);
            top_pts.push_back(kp_top[match.trainIdx].pt);
        }
        cv::Mat H = cv::findHomography(bottom_pts, top_pts, cv::RANSAC, 5.0);

        // 6. Calcular el crop_box
        cv::Mat warped_bottom, stitched_img;
        cv::Size final_size(top_img.cols, top_img.rows + bottom_img.rows);
        cv::warpPerspective(bottom_img, warped_bottom, H, final_size);
        stitched_img = warped_bottom.clone();
        top_img.copyTo(stitched_img(cv::Rect(0, 0, top_img.cols, top_img.rows)));

        // Se calcula el boundingRect sobre una versión gris de la imagen unida
        cv::Mat gray_stitched;
        if (stitched_img.channels() == 3) {
            cv::cvtColor(stitched_img, gray_stitched, cv::COLOR_BGR2GRAY);
        } else {
            gray_stitched = stitched_img;
        }
        std::vector<cv::Point> non_zero_coords;
        cv::findNonZero(gray_stitched, non_zero_coords);
        cv::Rect crop_box = cv::boundingRect(non_zero_coords);

        // 7. Guardar resultados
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

    static bool generate_calibration(const std::string& top_img_path, const std::string& bottom_img_path, const std::string& output_path, int top_rotation = -1, int bottom_rotation = -1, double scale_factor = 1.0) {
        std::cout << "Iniciando nueva calibración desde archivos..." << std::endl;
        cv::Mat top_img = cv::imread(top_img_path, cv::IMREAD_COLOR);
        cv::Mat bottom_img = cv::imread(bottom_img_path, cv::IMREAD_COLOR);
        if (top_img.empty() || bottom_img.empty()) { return false; }

        rotate_image(top_img, top_rotation);
        rotate_image(bottom_img, bottom_rotation);

        // Ahora 'scale_factor' es un parámetro conocido y se pasa correctamente
        return generate_calibration_logic(top_img, bottom_img, output_path, scale_factor);
    }

    static bool generate_calibration_from_data(py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& top_arr, py::array_t<unsigned char, py::array::c_style | py::array::forcecast>& bottom_arr, const std::string& output_path, int top_rotation = -1, int bottom_rotation = -1, double scale_factor = 1.0) {

        // Libera el GIL aquí. Todo lo que esté dentro de este bloque
        // se ejecutará sin bloquear el intérprete de Python.
        // py::gil_scoped_release release; 

        std::cout << "Iniciando nueva calibración desde datos en memoria..." << std::endl;
        cv::Mat top_img = nparray_to_mat(top_arr);
        cv::Mat bottom_img = nparray_to_mat(bottom_arr);
        if (top_img.empty() || bottom_img.empty()) { return false; }

        rotate_image(top_img, top_rotation);
        rotate_image(bottom_img, bottom_rotation);

        // Ahora 'scale_factor' es un parámetro conocido y se pasa correctamente
        return generate_calibration_logic(top_img, bottom_img, output_path, scale_factor);
    }

private:
    std::string config_path;
    cv::Mat H_cpu;
    cv::Rect crop_box;
    int m_top_rotation;
    int m_bottom_rotation;
    double m_scale_factor;
    std::mutex stitcher_mutex; // Mutex para proteger H_cpu y crop_box
};

// ========================================================================
// MODIFICADO: Definición del Módulo de Python (actualizar firma de transform_bbox)
// ========================================================================
PYBIND11_MODULE(stitcher_cpp, m) {
    m.doc() = "Módulo de C++ para stitching de imágenes acelerado por GPU";

    m.def("generate_calibration", &Stitcher::generate_calibration, "Genera calibración desde archivos.",
        py::arg("top_img_path"), py::arg("bottom_img_path"), py::arg("output_path"),
        py::arg("top_rotation") = -1, py::arg("bottom_rotation") = -1,
        py::arg("scale_factor") = 1.0); // Añadir scale_factor

    m.def("generate_calibration_from_data", &Stitcher::generate_calibration_from_data, "Genera calibración desde arrays de NumPy.",
        py::arg("top_arr"), py::arg("bottom_arr"), py::arg("output_path"),
        py::arg("top_rotation") = -1, py::arg("bottom_rotation") = -1,
        py::arg("scale_factor") = 1.0); // Añadir scale_factor

    py::class_<Stitcher>(m, "Stitcher")
        .def(py::init<const std::string&, int, int, double>(),
            py::arg("homography_path"),
            py::arg("top_rotation") = -1,
            py::arg("bottom_rotation") = -1,
            py::arg("scale_factor") = 1.0) // Añadir scale_factor

        .def("stitch", &Stitcher::stitch, "Une dos imágenes.",
            py::arg("top_arr"), py::arg("bottom_arr"),
            py::arg("blend_height") = 50, py::arg("v_offset") = 0)
        .def("transform_bbox", &Stitcher::transform_bbox, "Transforma un BBox de coordenadas originales a finales.",
            py::arg("bbox"), py::arg("cam_index"),
            py::arg("original_w"), py::arg("original_h"))
        .def("reload_calibration", &Stitcher::reload_calibration, "Recarga los parámetros de calibración.");
}