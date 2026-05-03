# Rover de Inspección Industrial Autónomo (NVIDIA Jetson) 🤖🏭

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NVIDIA](https://img.shields.io/badge/NVIDIA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)
![Intel RealSense](https://img.shields.io/badge/RealSense-3D_Vision-blue?style=for-the-badge)
![YOLOv8](https://img.shields.io/badge/YOLOv8-AI_Inference-red?style=for-the-badge)

Este repositorio contiene el sistema de control y visión para un rover autónomo diseñado para la inspección de infraestructuras industriales (tuberías, muros, tanques). El sistema utiliza una cámara de profundidad Intel RealSense y modelos de IA YOLOv8 para navegar de forma segura y detectar defectos estructurales.

## 🌟 Características Principales

- **Navegación Basada en Profundidad**: Algoritmo que analiza el mapa de profundidad en 3 zonas (Izquierda, Centro, Derecha) para evitar colisiones a menos de 0.8 metros.
- **Detección de Grietas y Corrosión**: Inferencia asíncrona mediante YOLOv8 para identificar fallos estructurales sin detener el movimiento del rover.
- **Fusión de Datos RGB-D**: Localización exacta (distancia en metros) de los defectos detectados mediante la alineación de cuadros de color y profundidad.
- **Registro Local Offline**: Almacenamiento automático de eventos en `defects_log.json` con capturas de imagen de los defectos encontrados (ideal para entornos sin internet).
- **Control Hardware Serial**: Traducción de comandos de IA a señales seriales para controladores de motores (Arduino/ESP32).

## 🚀 Instalación y Uso

### 1. Requisitos de Sistema
Instalar las dependencias de sistema para RealSense y OpenCV en tu Jetson:
```bash
sudo apt-get install libzmq3-dev
```

### 2. Instalación de Dependencias Python
```bash
pip install -r requirements.txt
```

### 3. Ejecución del Sistema
```bash
python main.py
```

## 📐 Estructura del Proyecto

- `main.py`: Orquestador principal que sincroniza la cámara, el navegador y el inspector.
- `vision_system.py`: Inicialización de la cámara RealSense y alineación de cuadros RGB-D.
- `navigator.py`: Lógica de evitación de obstáculos basada en la distancia media por zonas.
- `inspector.py`: Detección de defectos (grietas/corrosión) y gestión de logs locales.
- `rover_control.py`: Comunicación serial con el chasis físico a 115200 baudios.

## 📡 Protocolo de Control Serial
El sistema envía comandos de un solo byte al controlador de motores:
- `F`: Adelante (Forward)
- `L`: Giro Izquierda (Left)
- `R`: Giro Derecha (Right)
- `B`: Reversa (Reverse)
- `S`: Parada de Emergencia (Stop)

---
Desarrollado para misiones de inspección autónoma en entornos industriales críticos.
