import sys
import os

def check_cuda():
    print("=" * 50)
    print("DIAGNÓSTICO DE CUDA Y GPU")
    print("=" * 50)
    
    # Check Python version
    print(f"Versión de Python: {sys.version}")
    
    try:
        import torch
        print(f"PyTorch instalado: Versión {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        print(f"¿CUDA disponible para PyTorch?: {'SÍ' if cuda_available else 'NO'}")
        
        if cuda_available:
            print(f"Versión de CUDA detectada por PyTorch: {torch.version.cuda}")
            device_count = torch.cuda.device_count()
            print(f"Número de GPUs detectadas: {device_count}")
            
            for i in range(device_count):
                props = torch.cuda.get_device_properties(i)
                print(f"\nGPU {i}: {props.name}")
                print(f"  - Memoria Total: {props.total_memory / 1024**2:.0f} MB")
                print(f"  - Capacidad de Cómputo: {props.major}.{props.minor}")
                
                # Check for compatibility
                if props.major >= 8:
                    print("  - Nota: Esta GPU (Ampere o superior) funciona mejor con CUDA 11.8 o 12.1.")
                elif props.major >= 7:
                    print("  - Nota: Esta GPU (Turing) funciona bien con CUDA 11.8.")
                else:
                    print("  - Nota: Esta GPU es de una generación anterior.")
        else:
            print("\nAVISO: PyTorch no puede usar la GPU.")
            print("Causas comunes:")
            print("1. No tienes instalado PyTorch con soporte CUDA.")
            print("2. Los drivers de NVIDIA no están instalados o están desactualizados.")
            print("3. No tienes una tarjeta gráfica NVIDIA compatible.")
            
    except ImportError:
        print("\nERROR: PyTorch no está instalado en este entorno.")
        print("Ejecuta 'setup_env.bat' o usa 'fix_cuda.bat' para instalarlo.")

    print("\n" + "=" * 50)

if __name__ == "__main__":
    check_cuda()
