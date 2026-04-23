# Sử dụng base image chính hãng của PyTorch (đã bao gồm CUDA cho GPU NVIDIA, rất nhẹ và ổn định)
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

# Thiết lập khu vực làm việc trong Container
WORKDIR /app

# Ngăn apt-get kẹt ở các bước hỏi Yes/No hoặc đòi Timezone
ENV DEBIAN_FRONTEND=noninteractive

# Quét hệ thống Ubuntu nội bộ và cài đặt gói lõi FFmpeg (BẮT BUỘC để giải mã Audio)
RUN apt-get update && \
    apt-get install -y ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Cài đặt các thư viện Python (để tách Layer tối ưu Cache Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Tải trước file Model Whisper-Small (1GB) vào Image tránh bắt người dùng phải đợi tải mỗi khi Run Container
RUN python -c "from transformers import pipeline; pipeline('automatic-speech-recognition', model='openai/whisper-small')"

# Copy lại toàn bộ Code (web_app), Cấu hình (hparams) và Checkpoint (results) vào máy chủ 
COPY . /app/

# Lỗ hổng kết nối để gọi API
EXPOSE 8000

# Trỏ vào thư mục web_app để chạy lệnh nhằm giữ nguyên đường dẫn Tương đối (ROOT_DIR)
WORKDIR /app/web_app

# Lệnh khởi động Container vĩnh viễn
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
