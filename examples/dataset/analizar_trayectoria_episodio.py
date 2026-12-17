"""
Analiza la trayectoria de un episodio de un dataset de LeRobot.

Este ejemplo muestra cómo consultar los metadatos de un dataset público del
Hub, cargar un solo episodio, extraer los estados y las acciones de cada paso
y calcular estadísticas sencillas de la trayectoria con PyTorch. Al final
dibuja un gráfico ASCII del movimiento de la articulación que más se movió.

No necesitas un robot ni una GPU: solo conexión a internet para descargar el
dataset. Además, los vídeos no se descargan en este ejemplo: solo los estados
y las acciones, que son archivos mucho más ligeros.

Para ejecutarlo, desde la raíz del repositorio:

    uv run python examples/dataset/analizar_trayectoria_episodio.py

El dataset usado es el del tutorial oficial de difusión de LeRobot:
"lerobot/svla_so101_pickplace", un brazo SO-101 que recoge un objeto y lo
coloca en otro sitio.
"""

import torch

from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

# Dataset del tutorial oficial de difusión de LeRobot: un brazo SO-101 que
# recoge un objeto y lo coloca en otro sitio. Es público y no necesitas
# hardware para explorarlo.
REPO_ID = "lerobot/svla_so101_pickplace"

# Episodio que vamos a analizar (el primero).
EPISODIO = 0

# Claves de los datos que queremos estudiar. Son las claves estándar de
# LeRobot: el estado del robot en cada paso y la acción que se ejecutó.
CLAVE_ESTADO = "observation.state"
CLAVE_ACCION = "action"

# Ancho del gráfico ASCII (en caracteres).
ANCHO_GRAFICO = 60


def mostrar_estadisticas(nombre, tensores, fps):
    """Imprime el rango, la media y la velocidad media de cada dimensión."""
    print(f"\n{nombre} ({tensores.shape[1]} dimensiones):")
    print(f"  {'dim':>4} {'mínimo':>8} {'máximo':>8} {'media':>8} {'recorrido':>9}")
    for dim in range(tensores.shape[1]):
        valores = tensores[:, dim]
        minimo = valores.min().item()
        maximo = valores.max().item()
        media = valores.mean().item()
        print(f"  {dim:>4} {minimo:>8.3f} {maximo:>8.3f} {media:>8.3f} {maximo - minimo:>9.3f}")

    # Distancia total recorrida (suma de los cambios paso a paso) y velocidad
    # media: cuánto se mueve cada dimensión por segundo, de media.
    distancia = torch.abs(torch.diff(tensores, dim=0)).sum(dim=0)
    duracion_s = tensores.shape[0] / fps
    velocidad = distancia / duracion_s
    print(f"  Distancia total por dimensión: {[round(v, 3) for v in distancia.tolist()]}")
    print(f"  Velocidad media por dimensión: {[round(v, 3) for v in velocidad.tolist()]}")


def dibujar_grafico_ascii(serie, etiqueta, ancho=ANCHO_GRAFICO):
    """Dibuja un gráfico ASCII con la evolución de una serie en el tiempo.

    Cada fila es un paso del episodio (si hay más pasos que columnas, se toma
    una muestra uniforme) y la posición del "#" indica el valor: a la
    izquierda el mínimo de la serie y a la derecha el máximo.
    """
    valores = serie.tolist()
    minimo, maximo = min(valores), max(valores)
    print(f"\nGráfico ASCII de la {etiqueta} (de {minimo:.3f} a {maximo:.3f}):")
    paso = max(1, len(valores) // ancho)
    for i in range(0, len(valores), paso):
        valor = valores[i]
        if maximo == minimo:
            posicion = 0
        else:
            posicion = round((valor - minimo) / (maximo - minimo) * (ancho - 1))
        print(f"  paso {i:>4}: {' ' * posicion}#")


def main():
    # 1. Metadatos: solo descarga archivos pequeños (info.json, stats.json...).
    #    Todavía no descarga ni los datos ni los vídeos.
    metadatos = LeRobotDatasetMetadata(REPO_ID)
    print(f"Dataset: {REPO_ID}")
    print(f"Robot: {metadatos.robot_type}")
    print(f"Episodios: {metadatos.total_episodes}")
    print(f"Pasos en total: {metadatos.total_frames}")
    print(f"Pasos por segundo (fps): {metadatos.fps}")
    print(f"Tareas: {metadatos.tasks}")
    print("Características:")
    for clave, info in metadatos.features.items():
        print(f"  - {clave}: {info['dtype']} {tuple(info['shape'])}")

    # Comprobamos que el dataset tiene lo que este ejemplo necesita.
    for clave in (CLAVE_ESTADO, CLAVE_ACCION):
        if clave not in metadatos.features:
            print(f"\nEste dataset no tiene la clave {clave!r}.")
            print(f"Claves disponibles: {sorted(metadatos.features)}")
            return

    # 2. Cargamos solo el episodio elegido. Con download_videos=False no se
    #    descargan los vídeos: solo los estados y las acciones (archivos
    #    parquet, mucho más ligeros). Como el dataset cargado contiene un
    #    único episodio, sus pasos son los índices 0..num_frames-1.
    dataset = LeRobotDataset(REPO_ID, episodes=[EPISODIO], download_videos=False)
    print(f"\nEpisodio {EPISODIO}: {dataset.num_frames} pasos")
    print(f"Duración: {dataset.num_frames / dataset.fps:.2f} segundos")

    # 3. Extraemos los estados y las acciones sin tocar las cámaras. Con
    #    download_videos=False no se descargan los MP4, pero dataset[i]
    #    seguiría decodificando los fotogramas de cámara de cada paso antes
    #    de darnos el estado o la acción. Con select_columns leemos solo
    #    estas dos columnas: cada fila es un diccionario de tensores de
    #    PyTorch y nunca se decodifica una imagen.
    columnas = dataset.select_columns([CLAVE_ESTADO, CLAVE_ACCION])
    estados = torch.stack([columnas[i][CLAVE_ESTADO] for i in range(dataset.num_frames)])
    acciones = torch.stack([columnas[i][CLAVE_ACCION] for i in range(dataset.num_frames)])
    print(f"Estados: {tuple(estados.shape)}  Acciones: {tuple(acciones.shape)}")

    # 4. Estadísticas de la trayectoria.
    mostrar_estadisticas("Estado del robot", estados, dataset.fps)
    mostrar_estadisticas("Acciones", acciones, dataset.fps)

    # 5. Gráfico ASCII: la articulación que más se movió durante el episodio.
    recorrido = estados.amax(dim=0) - estados.amin(dim=0)
    articulacion = int(torch.argmax(recorrido))
    print(
        f"\nLa articulación que más se movió es la nº {articulacion} "
        f"(recorrido: {recorrido[articulacion]:.3f})."
    )
    dibujar_grafico_ascii(estados[:, articulacion], f"articulación {articulacion}")


if __name__ == "__main__":
    main()
