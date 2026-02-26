# Escalador-Texturas-GG V1
Herramienta diseñada para mejorar texturas e imágenes conservando perfectamente el canal de transparencia (Alpha).Ideal para artistas técnicos, modders y desarrolladores que necesitan reescalar activos manteniendo la fidelidad de sus máscaras originales.

# Generador y Aplicador de Máscaras - IA Upscale & Compare

<img width="1586" height="846" alt="image" src="https://github.com/user-attachments/assets/6e62cdfb-7f0a-4032-9cf3-a533d3a4abd4" />


## 🚀 Características Principales

- **Preservación de Transparencia**: Aplica máscaras de alta calidad (LANCZOS) de las imágenes originales a los resultados reescalados por IA.
- **IA Upscaling Integrado**: Soporta el uso de modelos de IA (ESRGAN, etc.) para mejorar la resolución de tus imágenes directamente.

- **Visor de Comparación de Próxima Generación**:
  - **Zoom Dinámico**: Rueda del ratón para inspeccionar detalles.
  - **Panning con Botón Izquierdo**: Arrastra la imagen para navegar por áreas específicas.
  - **Slider Interactivo**: Compara el "Antes" y "Después" deslizando una línea divisoria en tiempo real.
- **Modo Individual y por Lotes (Batch)**: Procesa imágenes una por una con control total o carpetas completas de forma automática.
- **Optimización de UI**: Interfaz responsiva diseñada para ser funcional incluso en ventanas reducidas, con etiquetas compactas ("IMG").
- **Soporte Multi-GPU**: Herramientas integradas para configurar y diagnosticar compatibilidad con tarjetas NVIDIA RTX series 1000 a 5000.

## 🛠️ Requisitos e Instalación

1. **Clonar/Descargar**: Descarga el repositorio en tu ordenador.
2. **Configuración Automática**: Ejecuta `setup_env.bat` para crear el entorno virtual e instalar las dependencias básicas.
3. **Modelos**: Coloca tus modelos de IA (.pth, .safetensors) en la carpeta `MODELS`.
   puedes descargar modelos [Descarga Modelos](https://openmodeldb.info/)
5. **Ejecución**: Usa `run_app.bat` para iniciar el programa, demora en abrir la primera vez, ten paciencia.

## 🔧 Solución de Problemas (CUDA/GPU)

Si tienes problemas para que el programa detecte tu tarjeta gráfica RTX:
- Ejecuta `fix_cuda.bat`.
- Selecciona la opción según tu serie (1000/2000 o 3000/4000/5000).
- La herramienta instalará automáticamente la versión de PyTorch más estable para tu hardware.

## 📦 Uso Directo

### Modo Individual:
1. Carga una IMG con canal Alpha.
2. Carga una IMG de destino o usa el botón **"Escalar y Aplicar Máscara"**, la primera generacion demora.
3. Usa el **Visor de Comparación** para verificar los bordes y la calidad.
4. Guarda el resultado final en formato PNG o WebP.

### Modo Lotes (Batch):
1. Selecciona la carpeta origen con tus IMGs originales.
2. Elige una carpeta de destino.
3. Decide si usarás un **Modelo IA** interno o una **Carpeta Externa** con imágenes ya mejoradas por otros medios.
4. ¡Inicia el proceso y deja que el programa haga el trabajo pesado!

---
*Desarrollado para optimizar el flujo de trabajo de texturizado moderno.*
