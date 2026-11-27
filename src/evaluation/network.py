# Track bandwitch size, from end and server
def saving_ratio(total_transferred: int, total_payload: int, baseline_header_size: int) -> float:
    baseline_total = total_payload + baseline_header_size
    if baseline_total == 0:
        return 0.0
    return (1 - (total_transferred / baseline_total)) * 100  # dalam persen (%)

def efective_throughput(total_bytes: int, N2N_transfer_time: float)->float:
    return total_bytes/N2N_transfer_time
# Effective Throughput (Goodput)
def effective_throughput_mbps(total_raw_bytes: int, e2e_transfer_time: float) -> float:
    if e2e_transfer_time <= 0:
        return 0.0
    total_bits = total_raw_bytes * 8
    return (total_bits / e2e_transfer_time) / 1_000_000  # dalam Mbps
