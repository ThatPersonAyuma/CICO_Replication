from PIL import Image
import importlib.util
import io
from pathlib import Path
import numpy as np

_CONTEXT_MODULE = None

def dynamic_tile_jpeg_compression(image_path, tile_configs):
    """
    Melakukan kompresi JPEG dinamis berdasarkan tile dengan ukuran dan kualitas berbeda.
    
    Parameters:
    - image_path (str): Path ke file gambar input.
    - tile_configs (list of dict): Daftar konfigurasi tile.
      Format tiap dict: {
          'box': (left, upper, right, lower), 
          'quality': int (1-95)
      }
      
    Returns:
    - list of dict: Berisi data tile yang telah dikompresi dalam bentuk byte.
    """
    img = Image.open(image_path)
    compressed_tiles = []
    
    for i, config in enumerate(tile_configs):
        box = config['box']
        quality = config.get('quality', 75)
        
        # Crop tile dari gambar utama berdasarkan koordinat box (left, upper, right, lower)
        tile = img.crop(box)
        
        # Gunakan BytesIO untuk menyimpan hasil kompresi JPEG di memori tanpa harus menulis file fisik berulang kali
        buffer = io.BytesIO()
        tile.save(buffer, format="JPEG", quality=quality)
        
        compressed_tiles.append({
            'id': i,
            'box': box,
            'quality': quality,
            'data': buffer.getvalue(),
            'size_bytes': len(buffer.getvalue())
        })
        
    return compressed_tiles

def reconstruct_image_from_tiles(compressed_tiles, original_size):
    """
    Merekonstruksi gambar kembali dari tile-tile terkompresi 
    untuk melihat hasil visual gabungannya.
    """
    canvas = Image.new("RGB", original_size)
    
    for item in compressed_tiles:
        box = item['box']
        tile_data = item['data']
        
        # Buka kembali tile dari byte data JPEG
        tile_img = Image.open(io.BytesIO(tile_data))
        # Tempelkan ke posisi aslinya pada kanvas
        canvas.paste(tile_img, box)
        
    return canvas

# --- Bridge CICO ke JPEG ---
def compress_jpeg_from_cico(
    image_path,
    quality_grid=None,
    tile_size=64,
    minimum_quality=15,
    maximum_quality=90,
):
    """
    Mengompres gambar dengan quality grid dari CICO.

    Parameters:
    - image_path (str): Path ke file gambar input.
    - quality_grid (array/list, optional): Quality CICO 0..1, bisa 2D
      (baris, kolom) atau flat urutan baris. Kalau None, grid dihitung
      dari src/context_derivation.py.
    - tile_size (int): Ukuran tile persegi.
    - minimum_quality (int): Batas bawah JPEG quality.
    - maximum_quality (int): Batas atas JPEG quality.

    Returns:
    - dict: Tile terkompresi, quality grid, ukuran, BPP, dan compression ratio.
    """
    global _CONTEXT_MODULE

    if tile_size < 1:
        raise ValueError("tile_size harus lebih dari 0")
    if not 1 <= minimum_quality <= maximum_quality <= 95:
        raise ValueError(
            "JPEG quality harus memenuhi 1 <= minimum <= maximum <= 95"
        )

    with Image.open(image_path) as image:
        width, height = image.size

    rows = (height + tile_size - 1) // tile_size
    columns = (width + tile_size - 1) // tile_size

    if quality_grid is None:
        if _CONTEXT_MODULE is None:
            module_path = (
                Path(__file__).resolve().parents[1] / "context_derivation.py"
            )
            spec = importlib.util.spec_from_file_location(
                "_cico_context_derivation",
                module_path,
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"tidak bisa memuat {module_path}")
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ModuleNotFoundError as exc:
                raise ImportError(
                    "context derivation membutuhkan OpenCV "
                    "(install opencv-python atau opencv-contrib-python)"
                ) from exc
            _CONTEXT_MODULE = module

        with Image.open(image_path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        grid = _CONTEXT_MODULE.extract_quality_grid(
            bgr,
            tile_size=tile_size,
            pad=True,
        )
        if grid is None:
            raise RuntimeError("context derivation tidak menghasilkan quality grid")
        grid = _CONTEXT_MODULE.normalize_quality_grid(grid)
    else:
        grid = np.asarray(quality_grid, dtype=np.float32)

    if grid.ndim == 1:
        if grid.size != rows * columns:
            raise ValueError(
                "quality grid flat harus berisi satu nilai per tile: "
                f"{grid.size} != {rows * columns}"
            )
        grid = grid.reshape(rows, columns)
    elif grid.ndim == 2:
        if grid.shape[0] < rows or grid.shape[1] < columns:
            raise ValueError(
                "quality grid lebih kecil dari grid tile gambar: "
                f"{grid.shape} vs {(rows, columns)}"
            )
        grid = grid[:rows, :columns]
    else:
        raise ValueError("quality_grid harus berupa array 1D atau 2D")

    if not np.isfinite(grid).all():
        raise ValueError("quality grid harus berisi nilai finite")
    if grid.min() < 0.0 or grid.max() > 1.0:
        raise ValueError("quality grid harus berada di rentang 0..1")

    tile_configs = []
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            right = min(left + tile_size, width)
            bottom = min(top + tile_size, height)
            quality = float(grid[top // tile_size, left // tile_size])
            jpeg_quality = int(
                round(
                    minimum_quality
                    + quality * (maximum_quality - minimum_quality)
                )
            )
            jpeg_quality = max(
                minimum_quality,
                min(maximum_quality, jpeg_quality),
            )
            tile_configs.append({
                "box": (left, top, right, bottom),
                "quality": jpeg_quality,
            })

    tiles = dynamic_tile_jpeg_compression(image_path, tile_configs)
    
    size_bytes = sum(tile["size_bytes"] for tile in tiles)
    raw_size_bytes = width * height * 3

    return {
        "tiles": tiles,
        "quality_grid": grid,
        "original_size": (width, height),
        "tile_size": tile_size,
        "size_bytes": size_bytes,
        "raw_size_bytes": raw_size_bytes,
        "bpp": (size_bytes * 8.0) / (width * height),
        "compression_ratio": raw_size_bytes / size_bytes if size_bytes else 0.0,
    }

# --- Contoh Penggunaan ---
if __name__ == "__main__":
    # Ganti dengan nama file gambar Anda
    input_image = "sample.jpg"
    
    try:
        with Image.open(input_image) as img:
            width, height = img.size
            
        print(f"Resolusi Gambar Asli: {width}x{height}")
        
        # Contoh pembagian grid 2x2 (4 tile) secara dinamis
        mid_w, mid_h = width // 2, height // 2
        
        # Konfigurasi ukuran tile dan kualitas kompresi per tile yang berbeda:
        # - Tile 1 (Kiri-Atas): Fokus utama, kualitas tinggi (90)
        # - Tile 2 (Kanan-Atas): Latar belakang, kualitas sangat rendah (15)
        # - Tile 3 (Kiri-Bawah): Sedang (50)
        # - Tile 4 (Kanan-Bawah): Tinggi (85)
        tile_configurations = [
            {'box': (0, 0, mid_w, mid_h), 'quality': 90},
            {'box': (mid_w, 0, width, mid_h), 'quality': 15},
            {'box': (0, mid_h, mid_w, height), 'quality': 50},
            {'box': (mid_w, mid_h, width, height), 'quality': 85}
        ]
        
        # 1. Jalankan proses kompresi dinamis per tile
        compressed_results = dynamic_tile_jpeg_compression(input_image, tile_configurations)
        
        # Informasi ukuran byte per tile
        for res in compressed_results:
            print(f"Tile {res['id']} | Box: {res['box']} | Quality: {res['quality']} | Size: {res['size_bytes']} bytes")
            
        # 2. Rekonstruksi gambar hasil kompresi dinamis
        reconstructed_image = reconstruct_image_from_tiles(compressed_results, (width, height))
        
        # Simpan hasil akhir
        output_filename = "output_dynamic_compressed.jpg"
        reconstructed_image.save(output_filename, quality=95) # Simpan kanvas akhir
        print(f"\nKompresi selesai! Gambar disimpan sebagai '{output_filename}'.")
        
    except FileNotFoundError:
        print(f"File '{input_image}' tidak ditemukan. Pastikan file gambar ada di direktori yang sama.")