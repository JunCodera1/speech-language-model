import sys
import time
import torch
import os

# Trỏ đường dẫn vào web app để mượn cấu trúc Của Máy Chủ Inference thực tế
sys.path.append(os.path.join(os.getcwd(), "web_app"))
from inference import SpeechLanguageIdentifier

if __name__ == "__main__":
    print("=== TỰ ĐỘNG ĐO LƯỜNG TỐC ĐỘ XỬ LÝ (LATENCY) BẰNG MILIGIÂY ===")
    
    print("\n1. Nạp mô hình (Load Model Checkpoint) sang VRAM...")
    model = SpeechLanguageIdentifier("hparams.yaml")
    device = model.device.type
    print(f" -> Đang sử dụng phần cứng: {device.upper()}")

    print("\n2. Chuẩn bị Tín hiệu Mẫu (5 giây độ dài 16,000 Hz)...")
    # Lấy một Sample Tensor Audio tương đương 5 giây âm thanh (16kHz x 5s = 80000)
    dummy_audio = torch.randn(1, 80000).to(model.device)

    print("3. Khởi động 10 vòng lặp ép xung (Warm-up GPU Caches)...")
    # PyTorch thường tốn thời gian chậm ở lần chạy đầu do phải cấp phát Memory (CUDA Warmup)
    with torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.float32):
        for _ in range(10):
            model.predict(dummy_audio)
                
    print("4. Bắt đầu đếm nhịp độ trễ (Latency) cho N=100 luồng API liên tiếp...")
    N_RUNS = 100
    
    # Đồng bộ hóa GPU trước khi tính giờ để lấy số đo chính xác 100%
    if device == "cuda":
        torch.cuda.synchronize()
        
    start_time = time.perf_counter()
    
    with torch.autocast(device_type=device, dtype=torch.float16 if device == "cuda" else torch.float32):
        for _ in range(N_RUNS):
            model.predict(dummy_audio)
    
    if device == "cuda":
        torch.cuda.synchronize()
        
    end_time = time.perf_counter()
    
    total_time_ms = (end_time - start_time) * 1000
    avg_latency_ms = total_time_ms / N_RUNS
    
    print("\n==============================================")
    print(f"📊 KẾT QUẢ ĐO ĐẠC NĂNG LỰC HỆ THỐNG API 📊")
    print(f" - Tổng thời gian xử lý {N_RUNS} Audio: {total_time_ms:.2f} ms")
    print(f" -> TỐC ĐỘ XỬ LÝ 1 FILE (Latency):      {avg_latency_ms:.2f} ms / file !")
    print(f" - Chỉ số Real-Time Factor (RTF):      {(avg_latency_ms/1000) / 5.0:.5f}")
    print("==============================================\n")
