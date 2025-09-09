import cv2
import numpy as np
import redis
import base64
from datetime import datetime
import time
import threading

# Importa nuestro módulo C++ recién compilado
import stitcher_cpp

# --- CONFIGURACIÓN ---
CAMERAS = ["cam0", "cam1"] # cam0 = top, cam1 = bottom
REDIS_HOST = "192.168.1.35"
REDIS_PORT = 6379
HOMOGRAPHY_PATH = "maps/homography.yml"
CALIBRATION_TOP_IMG_PATH = "calibration/top_image.jpg"
CALIBRATION_BOTTOM_IMG_PATH = "calibration/bottom_image.jpg"
CALIBRATION_TRIGGER_KEY = "trigger_calibration"
CALIBRATION_TRIGGER = True

BLEND_WIDTH = 50
V_OFFSET = 0

success = stitcher_cpp.generate_calibration(
                    CALIBRATION_TOP_IMG_PATH,
                    CALIBRATION_BOTTOM_IMG_PATH,
                    HOMOGRAPHY_PATH
                )

def decode_frame(frame_data):
    """Decodifica un frame en base64 a un array de NumPy."""
    img_bytes = base64.b64decode(frame_data)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

def calibration_updater_thread(redis_conn, stitcher_instance):
    """
    Este hilo recalcula la calibración periódicamente usando los
    últimos frames leídos de Redis.
    """
        
    while True:
        time.sleep(10) # Esperar 10 segundos entre cada intento de calibración
        print("Intentando recalibración automática en segundo plano...")
        try:
            # 1. Obtener los últimos frames de Redis (igual que en el bucle principal)
            last_key_name_top = redis_conn.get(f"last_frame_key_{CAMERAS[0]}")
            last_key_name_bottom = redis_conn.get(f"last_frame_key_{CAMERAS[1]}")

            if not last_key_name_top or not last_key_name_bottom:
                print("Calibración omitida: No hay frames disponibles en Redis.")
                continue

            pipe = redis_conn.pipeline()
            pipe.hget(f"gateway_frames_{CAMERAS[0]}_hash", last_key_name_top)
            pipe.hget(f"gateway_frames_{CAMERAS[1]}_hash", last_key_name_bottom)
            frame_b64_top, frame_b64_bottom = pipe.execute()
            
            if not frame_b64_top or not frame_b64_bottom:
                print("Calibración omitida: No se pudieron obtener los datos de los frames.")
                continue

            # 2. Decodificar los frames a imágenes de OpenCV
            img_top = decode_frame(frame_b64_top)
            img_bottom = decode_frame(frame_b64_bottom)

            # 3. Llamar a la NUEVA función de C++ con los datos de imagen
            success = stitcher_cpp.generate_calibration_from_data(
                img_top,
                img_bottom,
                HOMOGRAPHY_PATH
            )
            
            # 4. Si tuvo éxito, recargar en la instancia activa
            if success:
                stitcher_instance.reload_calibration()
                print("¡Calibración adaptativa recargada automáticamente con éxito!")
            else:
                print("Fallo en la recalibración adaptativa, se mantiene la anterior.")

        except Exception as e:
            print(f"Error en el hilo de recalibración adaptativa: {e}")

def main():
    global CALIBRATION_TRIGGER
    print("Iniciando microservicio de stitching...")
    
    # 1. Inicializar el Stitcher de C++
    try:
        stitcher = stitcher_cpp.Stitcher(HOMOGRAPHY_PATH)
        print("Módulo de C++ y homografía cargados correctamente.")
    except Exception as e:
        print(f"Error fatal al inicializar el módulo de C++: {e}")
        print("Asegúrate de que 'maps/homography.yml' existe y es válido.")
        return

    # 2. Conectar a Redis
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True)
    print("Conectado a Redis.")

    # Iniciar el hilo de actualización, pasándole la conexión a Redis
    updater_thread = threading.Thread(target=calibration_updater_thread, args=(r, stitcher), daemon=True)
    updater_thread.start()
    print("Hilo de recalibración adaptativa iniciado.")

    # 3. Bucle principal de procesamiento
    while True:
        try:
            # --- NUEVO: Lógica de Recalibración ---
            # if r.exists(CALIBRATION_TRIGGER_KEY):
            if CALIBRATION_TRIGGER:
                print("¡Disparador de calibración detectado!")
                
                # Llamar a la función estática de C++ para generar el nuevo archivo
                start_time = time.time()
                success = stitcher_cpp.generate_calibration(
                    CALIBRATION_TOP_IMG_PATH,
                    CALIBRATION_BOTTOM_IMG_PATH,
                    HOMOGRAPHY_PATH
                )
                end_time = time.time()
                elapsed_ms = (end_time - start_time) * 1000
                print(f"Generación de calibración completada en {elapsed_ms:.2f} ms.")
                
                if success:
                    # Si la generación fue exitosa, recargar en la instancia activa
                    stitcher.reload_calibration()
                    print("Calibración recargada en caliente.")
                else:
                    print("La recalibración ha fallado, se seguirán usando los parámetros antiguos.")

                # Eliminar la clave para no recalibrar en cada ciclo
                # r.delete(CALIBRATION_TRIGGER_KEY)
                CALIBRATION_TRIGGER = False

            
            # 1. Obtener los nombres de las claves de los últimos frames
            last_key_name_top = r.get(f"last_frame_key_{CAMERAS[0]}")
            last_key_name_bottom = r.get(f"last_frame_key_{CAMERAS[1]}")

            if not last_key_name_top or not last_key_name_bottom:
                time.sleep(0.005) # Esperar si el productor aún no ha escrito nada
                continue

            # 2. Pedir solo esos frames específicos usando HGET
            pipe = r.pipeline()
            pipe.hget(f"gateway_frames_{CAMERAS[0]}_hash", last_key_name_top)
            pipe.hget(f"gateway_frames_{CAMERAS[1]}_hash", last_key_name_bottom)
            frame_b64_top, frame_b64_bottom = pipe.execute()

            # Leer los BBoxes ---
            pipe.hgetall(f"scanned_codes_hash_{CAMERAS[0]}")
            pipe.hgetall(f"scanned_codes_hash_{CAMERAS[1]}")
            scanned_codes_top, scanned_codes_bottom = pipe.execute()
            
            if not frame_b64_top or not frame_b64_bottom:
                time.sleep(0.005)
                continue

            # Decodificar frames
            img_top = decode_frame(frame_b64_top)
            img_bottom = decode_frame(frame_b64_bottom)

            # --- Llamadas al Módulo C++ ---
            start_time = time.time()
            
            # 4. Realizar el stitching
            # stitched_image = stitcher.stitch(img_top, img_bottom)
            stitched_image = stitcher.stitch(img_top, img_bottom, blend_height=BLEND_WIDTH, v_offset=V_OFFSET)
            
            # 5. Transformar BBoxes
            all_bboxes = []
            if scanned_codes_top:
                # La decodificación y el parseo dependen de tu formato de mensaje
                # Esto es un ejemplo conceptual
                # bboxes = parse_scanned_codes_message(scanned_codes_top)
                # for bbox in bboxes:
                #    transformed = stitcher.transform_bbox(bbox, 0)
                #    all_bboxes.append(transformed)
                pass # Añadir tu lógica de parseo aquí
                
            if scanned_codes_bottom:
                # bboxes = parse_scanned_codes_message(scanned_codes_bottom)
                # for bbox in bboxes:
                #    transformed = stitcher.transform_bbox(bbox, 1)
                #    all_bboxes.append(transformed)
                pass # Añadir tu lógica de parseo aquí
           
            processing_time = (time.time() - start_time) * 1000
            print(f"Stitching y transformación completados en {processing_time:.2f} ms.")

            # 6. Escribir resultados en Redis
            _, buffer_jpg = cv2.imencode(".jpg", stitched_image)
            frame_base64 = base64.b64encode(buffer_jpg).decode('utf-8')
            
            # Escribir el frame unido
            r.hset("stitched_frames", mapping={f"frame_{datetime.now().timestamp()}": frame_base64})
            
            # Escribir los BBoxes transformados (requiere la lógica de empaquetado)
            # r.hset("stitched_scanned_codes", ...)

        except Exception as e:
            print(f"Error en el bucle principal: {e}")
            time.sleep(1)

if __name__ == "__main__":
    main()