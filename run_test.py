import redis
import docker
import time
import base64
import cv2
import numpy as np
from datetime import datetime
import threading

# --- CONFIGURACIÓN ---
REDIS_HOST = "localhost"
REDIS_PORT = 6379
REDIS_CONTAINER_NAME = "inventory-redis"
CAMERAS = ["cam0", "cam1"]
TOP_IMG_PATH = "data/test_top_gray2.jpg"
BOTTOM_IMG_PATH = "data/test_bottom_gray2.jpg"
INPUT_FPS = 15
MAX_FRAMES_PER_CAMERA = 45


def setup_redis_container():
    """Se asegura de que un contenedor Redis esté corriendo usando Docker."""
    print("Verificando el estado del contenedor de Redis...")
    try:
        client = docker.from_env()
        container = client.containers.get(REDIS_CONTAINER_NAME)
        if container.status == "running":
            print(f" El contenedor '{REDIS_CONTAINER_NAME}' ya está en ejecución.")
            return
        else:
            print(f"El contenedor '{REDIS_CONTAINER_NAME}' existe pero está detenido. Iniciando...")
            container.start()
            print(" Contenedor iniciado.")
    except docker.errors.NotFound:
        print(f"No se encontró el contenedor '{REDIS_CONTAINER_NAME}'. Creándolo...")
        client.containers.run(
            'redis:latest',
            name=REDIS_CONTAINER_NAME,
            ports={'6379/tcp': 6379},
            detach=True
        )
        print(f" Contenedor '{REDIS_CONTAINER_NAME}' creado y en ejecución.")
    except Exception as e:
        print(f" Error al interactuar con Docker: {e}")
        print("Asegúrate de que Docker está instalado, en ejecución y que tienes los permisos necesarios.")
        exit(1)
    time.sleep(2) # Darle un momento a Redis para que se inicie completamente


# --- INICIO DE LA CORRECCIÓN ---

def producer_loop(r, stop_event):
    """Bucle principal que publica imágenes a una velocidad constante y precisa."""
    print(f"Iniciando productor de imágenes. Objetivo: {INPUT_FPS} FPS.")
    
    img_top = cv2.imread(TOP_IMG_PATH)
    _, buffer_top = cv2.imencode(".jpg", img_top)
    frame_base64_top = base64.b64encode(buffer_top).decode('utf-8')

    img_bottom = cv2.imread(BOTTOM_IMG_PATH)
    _, buffer_bottom = cv2.imencode(".jpg", img_bottom)
    frame_base64_bottom = base64.b64encode(buffer_bottom).decode('utf-8')

    period = 1.0 / INPUT_FPS
    next_frame_time = time.time()

    while not stop_event.is_set():
        # 1. Espera precisa para mantener los FPS
        sleep_time = next_frame_time - time.time()
        if sleep_time > 0:
            time.sleep(sleep_time)
        next_frame_time += period

        # 2. Publica el frame
        timestamp = time.time()
        frame_key = f"frame_{timestamp}"
        
        pipe = r.pipeline()
        # Escribir en el HASH
        pipe.hset(f"gateway_frames_{CAMERAS[0]}_hash", frame_key, frame_base64_top)
        pipe.hset(f"gateway_frames_{CAMERAS[1]}_hash", frame_key, frame_base64_bottom)
        # Escribir en el SORTED SET para seguimiento y limpieza
        pipe.zadd(f"frame_index_{CAMERAS[0]}", {frame_key: timestamp})
        pipe.zadd(f"frame_index_{CAMERAS[1]}", {frame_key: timestamp})
        # Actualizar el puntero al último frame
        pipe.set(f"last_frame_key_{CAMERAS[0]}", frame_key)
        pipe.set(f"last_frame_key_{CAMERAS[1]}", frame_key)
        pipe.execute()

def cleaner_loop(r, stop_event):
    """Bucle que se ejecuta en segundo plano para limpiar frames antiguos de forma eficiente."""
    print(f"Iniciando limpiador en segundo plano (límite: {MAX_FRAMES_PER_CAMERA} frames).")
    while not stop_event.is_set():
        for cam in CAMERAS:
            hash_key = f"gateway_frames_{cam}_hash"
            index_key = f"frame_index_{cam}"
            
            # Contar cuántos frames hay en el índice
            current_size = r.zcard(index_key)
            
            if current_size > MAX_FRAMES_PER_CAMERA:
                # 1. Determinar cuántos frames borrar
                num_to_delete = current_size - MAX_FRAMES_PER_CAMERA
                
                # 2. Obtener las claves de los frames más antiguos del SORTED SET (muy rápido)
                keys_to_delete = r.zrange(index_key, 0, num_to_delete - 1)
                
                if keys_to_delete:
                    # 3. Borrar del HASH y del SORTED SET en una sola transacción
                    pipe = r.pipeline()
                    pipe.hdel(hash_key, *keys_to_delete)
                    pipe.zrem(index_key, *keys_to_delete)
                    pipe.execute()
                    print(f"\n🧹 Limpiados {len(keys_to_delete)} frames de {cam}.")
        
        # El limpiador puede correr con menos frecuencia
        time.sleep(3) 
# --- FIN DE LA CORRECCIÓN ---


def main():
    """Función principal que orquesta la prueba."""
    setup_redis_container()
    
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0) # No decodificar respuestas
        r.ping()
        print("✅ Conexión a Redis exitosa.")
    except redis.exceptions.ConnectionError as e:
        print(f"🚨 No se pudo conectar a Redis: {e}")
        return

    # Limpiar todo para empezar de cero
    r.flushdb()
    print("🧹 Base de datos de Redis limpiada.")

    stop_event = threading.Event()
    producer_thread = threading.Thread(target=producer_loop, args=(r, stop_event))
    cleaner_thread = threading.Thread(target=cleaner_loop, args=(r, stop_event))
    
    latencies = []
    
    try:
        producer_thread.start()
        cleaner_thread.start()
        print("\n--- INICIANDO PRUEBA DE RENDIMIENTO ---")
        print("Presiona Ctrl+C para detener.")
        
        # Dar un pequeño margen para que el productor arranque
        time.sleep(0.5)

        while True:
            start_time = time.time()
            
            # Esperar el resultado del stitcher
            # Usamos blpop para esperar de forma eficiente en lugar de un bucle while
            # (Asumimos que el stitcher publicará en una LISTA para esto)
            # Para mantener la compatibilidad con el código actual, seguimos usando HASH
            result = r.hgetall("stitched_frames")
            while not result:
                if time.time() - start_time > 2.0:
                    print("\nTIMEOUT: No se recibió respuesta del servicio de stitching.", end='')
                    break
                time.sleep(0.001)
                result = r.hgetall("stitched_frames")
            
            if not result:
                continue

            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)

            # --- CAMBIO: Capturar los datos del frame antes de borrar ---
            # Asumimos que solo hay un frame en el hash
            frame_key = list(result.keys())[0]
            last_stitched_frame_data = result[frame_key]
            
            r.delete("stitched_frames")
            
            if len(latencies) > 100:
                latencies.pop(0)
            
            avg_latency = np.mean(latencies)
            avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0
            
            print(f"Latencia E2E: {latency_ms:.2f} ms | Promedio: {avg_latency:.2f} ms | FPS Promedio: {avg_fps:.2f}", end='\r')
            
    except KeyboardInterrupt:
        print("\n--- PRUEBA DETENIDA ---")
    finally:
        stop_event.set()
        producer_thread.join()
        cleaner_thread.join()
        print("Productor y limpiador detenidos.")
        
        print("🧹 Realizando limpieza final de Redis...")
        pipe = r.pipeline()
        pipe.delete("stitched_frames")
        for cam in CAMERAS:
            pipe.delete(f"gateway_frames_{cam}_hash")
            pipe.delete(f"frame_index_{cam}")
            pipe.delete(f"last_frame_key_{cam}")
        pipe.execute()
        print("✅ Hashes de Redis limpiados.")
        
        # --- CAMBIO: Guardar la última imagen capturada ---
        if last_stitched_frame_data:
            print("💾 Guardando el último frame procesado...")
            try:
                img_bytes = base64.b64decode(last_stitched_frame_data)
                img_array = np.frombuffer(img_bytes, dtype=np.uint8)
                stitched_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                cv2.imwrite("final_stitched_result.jpg", stitched_image)
                print("✅ Imagen guardada como 'final_stitched_result.jpg'.")
            except Exception as e:
                print(f"🚨 No se pudo guardar la imagen: {e}")
        
        avg_latency = np.mean(latencies) if latencies else 0
        avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0
        print(f"\nResultados Finales:")
        print(f"  - Latencia E2E Promedio: {avg_latency:.2f} ms")
        print(f"  - Rendimiento Promedio: {avg_fps:.2f} FPS")

if __name__ == "__main__":
    main()