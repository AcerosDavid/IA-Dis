"""
exportar_openvino.py — Exportar modelo YOLO a formato OpenVINO

OpenVINO ofrece 2-3x más velocidad en CPU Intel comparado con ONNX Runtime.

Uso:
    python -m scripts.training.exportar_openvino --model models/best_2.pt --output models/best_2_openvino
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Necesitas instalar ultralytics: pip install ultralytics")


def exportar_a_openvino(model_path: str, output_dir: str, imgsz: int = 640, half: bool = False):
    """
    Exporta modelo YOLO a formato OpenVINO.

    Args:
        model_path: Ruta al modelo .pt
        output_dir: Directorio para guardar archivos OpenVINO (.xml + .bin)
        imgsz: Tamaño de imagen para exportación
        half: Usar FP16 (más rápido, menos preciso)
    """
    print("=" * 60)
    print("EXPORTAR MODELO YOLO A OPENVINO")
    print("=" * 60)

    model_path = Path(model_path)
    output_dir = Path(output_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Modelo no encontrado: {model_path}")

    print(f"\nModelo: {model_path}")
    print(f"Output: {output_dir}")
    print(f"ImgSz: {imgsz}")
    print(f"Half (FP16): {half}")
    print("=" * 60)

    # Cargar modelo
    print("\nCargando modelo YOLO...")
    model = YOLO(model_path)

    # Crear directorio de output
    output_dir.mkdir(parents=True, exist_ok=True)

    # Exportar a OpenVINO
    print("\nExportando a OpenVINO...")
    print("Esto puede tomar unos minutos...")

    try:
        # Cambiar al directorio del modelo para que Ultralytics guarde ahí
        import os
        original_dir = os.getcwd()
        model_dir = model_path.parent
        os.chdir(str(model_dir))

        model.export(
            format="openvino",
            imgsz=imgsz,
            half=half,
            dynamic=True,  # Soporta múltiples tamaños de imagen
            simplify=True,  # Simplifica el modelo
        )

        # Volver al directorio original
        os.chdir(original_dir)

        # Mover archivos al directorio de output
        xml_file = model_dir / f"{model_path.stem}_openvino.xml"
        bin_file = model_dir / f"{model_path.stem}_openvino.bin"
        mapping_file = model_dir / f"{model_path.stem}_openvino.mapping"

        if xml_file.exists():
            xml_file.rename(output_dir / f"{output_dir.name}.xml")
        if bin_file.exists():
            bin_file.rename(output_dir / f"{output_dir.name}.bin")
        if mapping_file.exists():
            mapping_file.rename(output_dir / f"{output_dir.name}.mapping")

        print("\n✅ Exportación completada con éxito!")
        print(f"\nArchivos generados en {output_dir}:")
        print(f"  - {output_dir.name}.xml (estructura del modelo)")
        print(f"  - {output_dir.name}.bin (pesos del modelo)")
        print(f"  - {output_dir.name}.mapping (mapeo de clases)")

    except Exception as e:
        print(f"\n❌ Error durante exportación: {e}")
        raise

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Exportar modelo YOLO a OpenVINO")
    parser.add_argument("--model", required=True, help="Ruta al modelo .pt")
    parser.add_argument("--output", required=True, help="Directorio de output (sin extensión)")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de imagen")
    parser.add_argument("--half", action="store_true", help="Usar FP16 (más rápido, menos preciso)")

    args = parser.parse_args()

    exportar_a_openvino(
        model_path=args.model,
        output_dir=args.output,
        imgsz=args.imgsz,
        half=args.half
    )


if __name__ == "__main__":
    main()
