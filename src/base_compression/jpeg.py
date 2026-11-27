from PIL import Image
import io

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