import base64
import io
import json
import sys
import time
import zlib
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.base_compression.compressai_codec import decompress_image
from src.base_compression.jpeg import reconstruct_image_from_tiles
from src.evaluation.network import effective_throughput_mbps, saving_ratio

app = FastAPI()

# Estimasi ukuran header HTTP standar saat tanpa kompresi (misal: ~150 bytes)
BASELINE_HTTP_HEADER_BYTES = 150


@app.middleware("http")
async def catat_waktu_awal(request: Request, call_next):
    # Catat waktu tepat saat request awal masuk ke server
    request.state.t_request_start = time.perf_counter()
    return await call_next(request)


def _decode_cico_compressai(payload_bytes):
    paket = json.loads(payload_bytes.decode("utf-8"))
    tinggi, lebar = paket["original_size"]
    for tile in paket["tiles"]:
        tile_bytes = base64.b64decode(tile["data"])
        decompress_image(tile_bytes, channel_order="rgb")
    return tinggi * lebar * 3, (lebar, tinggi)


def _decode_cico_jpeg(payload_bytes):
    paket = json.loads(payload_bytes.decode("utf-8"))
    lebar, tinggi = paket["original_size"]
    tiles = []
    for tile in paket["tiles"]:
        tiles.append({
            "box": tuple(tile["box"]),
            "data": base64.b64decode(tile["data"]),
        })
    reconstruct_image_from_tiles(tiles, (lebar, tinggi))
    return lebar * tinggi * 3, (lebar, tinggi)


def _dekompresi_payload(algo, payload_bytes):
    # Mengembalikan (ukuran_data_asli_bytes, (lebar, tinggi) atau None)
    if algo == "gzip" or algo == "deflate":
        raw_payload = zlib.decompress(payload_bytes)
        return len(raw_payload), None

    if algo == "none" or algo == "raw" or algo == "jpeg" or algo == "png":
        try:
            img = Image.open(io.BytesIO(payload_bytes)).convert("RGB")
            lebar, tinggi = img.size
            return lebar * tinggi * 3, (lebar, tinggi)
        except Exception:
            if algo == "jpeg" or algo == "png":
                raise
            return len(payload_bytes), None

    if algo == "compressai":
        recon = decompress_image(payload_bytes, channel_order="rgb")
        tinggi, lebar = recon.shape[:2]
        return lebar * tinggi * 3, (lebar, tinggi)

    if algo == "cico-compressai":
        return _decode_cico_compressai(payload_bytes)

    if algo == "cico-jpeg":
        return _decode_cico_jpeg(payload_bytes)

    raise HTTPException(status_code=415, detail=f"Algoritma '{algo}' tidak didukung")


def _hitung_evaluasi(algo, compressed_payload, headers, t_request_start, t_receive_end):
    if not compressed_payload:
        raise HTTPException(status_code=400, detail="Payload kosong")

    # Waktu respon awal (request masuk) hingga seluruh file selesai diterima server
    t_request_to_received = t_receive_end - t_request_start

    # Ambil metadata tambahan dari header client (opsional)
    t_client_compress = float(headers.get("x-client-compress-time", 0.0))
    t_network_est = float(headers.get("x-network-time", t_request_to_received))

    # Dekompresi payload di server
    t_decomp_start = time.perf_counter()
    try:
        total_payload, image_size = _dekompresi_payload(algo, compressed_payload)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal dekompresi payload: {str(e)}")
    t_decomp_end = time.perf_counter()

    # Kalkulasi ukuran data (bytes)
    compressed_size = len(compressed_payload)
    actual_header_size = sum(len(k) + len(v) + 4 for k, v in headers.items())
    total_transferred = compressed_size + actual_header_size

    # Kalkulasi waktu & metrik evaluasi
    t_server_decompress = t_decomp_end - t_decomp_start
    t_server_total = t_decomp_end - t_request_start
    n2n_transfer_time = t_client_compress + t_network_est + t_server_decompress

    ratio = saving_ratio(total_transferred, total_payload, BASELINE_HTTP_HEADER_BYTES)
    goodput_mbps = effective_throughput_mbps(total_payload, n2n_transfer_time)
    bpp = None
    if image_size is not None:
        lebar, tinggi = image_size
        bpp = round((compressed_size * 8.0) / (lebar * tinggi), 4)

    return {
        "status": "evaluated",
        "algorithm": algo,
        "image_size": list(image_size) if image_size is not None else None,
        "sizes_bytes": {
            "raw_payload": total_payload,
            "compressed_payload": compressed_size,
            "actual_header": actual_header_size,
            "total_transferred": total_transferred,
        },
        "latency_seconds": {
            "request_to_received": round(t_request_to_received, 6),
            "server_decompress": round(t_server_decompress, 6),
            "server_total": round(t_server_total, 6),
            "client_compress": round(t_client_compress, 6),
            "network_receive": round(t_network_est, 6),
            "n2n_total": round(n2n_transfer_time, 6),
        },
        "metrics": {
            "bpp": bpp,
            "compression_ratio": round(total_payload / compressed_size, 2),
            "bandwidth_saving_ratio_percent": round(ratio, 2),
            "effective_throughput_mbps": round(goodput_mbps, 4),
        },
    }


@app.post("/detect")
async def detect_and_evaluate(request: Request):
    # Waktu mulai request diambil dari middleware (atau fallback sekarang)
    t_request_start = getattr(request.state, "t_request_start", time.perf_counter())

    # Baca seluruh body file dari jaringan sampai selesai
    compressed_payload = await request.body()
    t_receive_end = time.perf_counter()

    # Prioritaskan header x-compression, fallback ke content-encoding
    algo = request.headers.get(
        "x-compression", request.headers.get("content-encoding", "none")
    ).lower()

    return _hitung_evaluasi(
        algo, compressed_payload, request.headers, t_request_start, t_receive_end
    )


@app.post("/detect/file")
async def detect_upload_file(request: Request, file: UploadFile = File(...), algo: str = "none"):
    # Endpoint upload file langsung (bisa dicoba dari Swagger /docs tanpa bikin client)
    t_request_start = getattr(request.state, "t_request_start", time.perf_counter())
    compressed_payload = await file.read()
    t_receive_end = time.perf_counter()

    return _hitung_evaluasi(
        algo.lower(), compressed_payload, request.headers, t_request_start, t_receive_end
    )



@app.post("/detect")
async def detect_and_evaluate(request: Request):
    # Waktu mulai request diambil dari middleware (atau fallback sekarang)
    t_request_start = getattr(request.state, "t_request_start", time.perf_counter())

    # Baca seluruh body file dari jaringan sampai selesai
    compressed_payload = await request.body()
    t_receive_end = time.perf_counter()

    # Prioritaskan header x-compression, fallback ke content-encoding
    algo = request.headers.get(
        "x-compression", request.headers.get("content-encoding", "none")
    ).lower()

    return _hitung_evaluasi(
        algo, compressed_payload, request.headers, t_request_start, t_receive_end
    )


@app.post("/detect/file")
async def detect_upload_file(request: Request, file: UploadFile = File(...), algo: str = "none"):
    # Endpoint upload file langsung (bisa dicoba dari Swagger /docs tanpa bikin client)
    t_request_start = getattr(request.state, "t_request_start", time.perf_counter())
    compressed_payload = await file.read()
    t_receive_end = time.perf_counter()

    return _hitung_evaluasi(
        algo.lower(), compressed_payload, request.headers, t_request_start, t_receive_end
    )