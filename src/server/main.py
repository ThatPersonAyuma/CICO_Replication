import time
import zlib
from evaluation.network import effective_throughput_mbps, saving_ratio
from fastapi import FastAPI, HTTPException, Request, Response

app = FastAPI()

# Estimasi ukuran header HTTP standar saat tanpa kompresi (misal: ~150 bytes)
BASELINE_HTTP_HEADER_BYTES = 150 

@app.post("/detect")
async def detect_and_evaluate(request: Request):
    # Catat waktu tepat saat server selesai membaca seluruh body dari jaringan
    t_receive_start = time.perf_counter()
    compressed_payload = await request.body()
    t_receive_end = time.perf_counter()

    if not compressed_payload:
        raise HTTPException(status_code=400, detail="Payload kosong")

    # 1. Ambil konteks metadata dari header yang dikirim client
    algo = request.headers.get("content-encoding", "none").lower()
    # Waktu kompresi di sisi client (dalam detik), default 0 jika tidak dikirim
    t_client_compress = float(request.headers.get("x-client-compress-time", 0.0))
    # Durasi transmisi jaringan (opsional: dikirim client atau diestimasi dari waktu baca body)
    t_network_est = float(request.headers.get("x-network-time", t_receive_end - t_receive_start))

    # 2. Dekompresi payload untuk mendapatkan ukuran data asli (total_payload)
    t_decomp_start = time.perf_counter()
    try:
        if algo == "gzip" or algo == "deflate":
            raw_payload = zlib.decompress(compressed_payload)
        elif algo == "none":
            raw_payload = compressed_payload
        else:
            raise HTTPException(status_code=415, detail=f"Algoritma '{algo}' tidak didukung")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal dekompresi payload: {str(e)}")
    t_decomp_end = time.perf_counter()

    # 3. Kalkulasi Ukuran Data (Bytes)
    compressed_size = len(compressed_payload)
    total_payload = len(raw_payload)  # Ukuran data asli sebelum dikompresi
    
    # Hitung ukuran header aktual yang diterima server (+4 byte untuk ': ' dan '\r\n' per baris header)
    actual_header_size = sum(len(k) + len(v) + 4 for k, v in request.headers.items())
    total_transferred = compressed_size + actual_header_size

    # 4. Kalkulasi Waktu & Metrik Evaluasi
    t_server_decompress = t_decomp_end - t_decomp_start
    n2n_transfer_time = t_client_compress + t_network_est + t_server_decompress

    ratio = saving_ratio(total_transferred, total_payload, BASELINE_HTTP_HEADER_BYTES)
    goodput_mbps = effective_throughput_mbps(total_payload, n2n_transfer_time)

    # (Opsional) Lanjutkan proses deteksi dengan raw_payload di sini...
    # result = run_detection_model(raw_payload)

    return {
        "status": "evaluated",
        "algorithm": algo,
        "sizes_bytes": {
            "raw_payload": total_payload,
            "compressed_payload": compressed_size,
            "actual_header": actual_header_size,
            "total_transferred": total_transferred
        },
        "latency_seconds": {
            "client_compress": round(t_client_compress, 6),
            "network_receive": round(t_network_est, 6),
            "server_decompress": round(t_server_decompress, 6),
            "n2n_total": round(n2n_transfer_time, 6)
        },
        "metrics": {
            "bandwidth_saving_ratio_percent": round(ratio, 2),
            "effective_throughput_mbps": round(goodput_mbps, 4)
        }
    }