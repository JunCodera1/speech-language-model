# 🎙️ VoiceAI: Multilingual Language Identification & Speech-To-Text Pipeline

> Một hệ thống Trí Tuệ Nhân Tạo toàn diện với khả năng Phân loại Ngôn ngữ (Language ID) và Bóc băng Giọng nói (ASR - Transcribe) thời gian thực theo chuẩn Công nghiệp.

## 🌟 Chức năng nổi bật
- **Nhận diện 5 Ngôn Ngữ Tức Thì (LID):** Khả năng lọc và phân biệt `Tiếng Việt 🇻🇳`, `Tiếng Anh 🇬🇧`, `Tiếng Nhật 🇯🇵`, `Tiếng Hàn 🇰🇷`, và `Tiếng Trung 🇨🇳`. Sử dụng lõi kiến trúc Neural **ECAPA-TDNN** (SpeechBrain) hạng nặng, được ghi nhận đạt độ chính xác **98.03%** trong môi trường nhiễu.
- **Phiên dịch Chính Tả Bóc Băng (Speech-to-Text):** Hệ thống Pipeline kép độc đáo. Sau khi đoán ngôn ngữ, nó tự động bơm cờ hiệu vào **OpenAI Whisper (Small)** để gỡ băng nguyên bản mọi câu văn bạn nói. Độ nhạy và độ chính xác vô tiền khoáng hậu.
- **FastAPI Realtime Engine:** Hệ thống API Microservices chạy ngầm sử dụng Pydantic. Nhận định dạng Audio cục bộ (Ogg/Webm/MP3/WAV) và nhả kết quả cấu trúc JSON chỉ trong `< 1` giây tính toán.
- **Tương thích Nền tảng (CI/CD):** Dễ dàng gắn thẳng vào các Flow Webhooks, Telegram Bots, hay **n8n Automation** dành cho Doanh nghiệp.
- **100% Docker Ready:** Khả năng Scale vô hạn với Docker, gánh mượt mà cả 2 nền tảng phần cứng CUDA Tensor và CPU thường.

## 🛠️ Cấp phép & Cấu trúc Thư mục
- `train.py` & `hparams.yaml`: Bộ não Training của hệ thống (Trang bị Learning Rate Scheduler, Dynamic Batching và Checkpoint Memory).
- `create_csv.py`: Tự động cân bằng chuẩn mẫu (Stratify) kho Audio thô, chắt lọc tạp âm tự động chia 80/10/10 siêu mượt.
- `run_test.py`: Trích xuất Báo cáo Test Model vào tệp ma trận nhầm lẫn chuyên sâu.
- `web_app/`: Cụm File Backend phục vụ quá trình Test máy chủ cục bộ - Đi kèm File Frontend tĩnh bọc bằng Glassmorphism CSS siêu cao cấp.
- `Dockerfile` & `requirements.txt`: Bộ lõi nén đóng gói Application Container.

---

## 🚀 Khởi chạy App Nhanh (Dành cho Người Dùng qua Docker)
Được khuyến nghị tuyệt đối để tái tạo môi trường chuẩn, loại bỏ 100% rủi ro đụng độ thư viện âm thanh (Audio API / FFMpeg).

**Bước 1: Bọc mã nguồn thành Docker Image**
```bash
docker build -t voice-ai-server .
```

**Bước 2: Treo máy chủ vĩnh viễn với Container (GPU / CPU tuỳ ý)**
```bash
# Ưu tiên khai phóng sức mạnh GPU NVIDIA nếu có cài Driver CUDA 11/12+:
docker run -d --name voice-app --gpus all -p 8000:8000 voice-ai-server

# Tuy nhiên Code hoạt động ngon lành cả trên CPU Laptop thường:
docker run -d --name voice-app -p 8000:8000 voice-ai-server
```
👉 Sau khi Terminal báo khởi chạy thành công, truy cập giao diện Demo Test tại trình duyệt đồ hoạ: `http://localhost:8000`

---

## ⚙️ Chạy bằng Cài Đặt Local Thủ công (Dành cho Dev)
Yêu cầu hệ thống Ubuntu/Linux (Hoặc WSL Windows) phải cài sẵn `FFmpeg`.
```bash
# 1. Cài đặt các thư viện AI đặc thù
pip install -r requirements.txt

# 2. Khởi động Giao diện Inference 
cd web_app
python server.py
```

---

## 🧠 Huấn Luyện Lại Model (Training)
Mô hình sinh ra để chạy thuần Cloud (Kaggle/Colab) mạnh mẽ. Nếu bạn muốn thay đổi data nguồn để Train lại từ đầu:
1. Chạy `python create_csv.py` để sinh bộ não Metadata Metadata-Tree `.csv` (Data sạch rác).
2. Chạy `python train.py hparams.yaml` để đổ Data vào luyện đan trên ECAPA-TDNN.
3. Test kết quả cuối (Epoch tốt nhất) thông qua `python run_test.py hparams.yaml`.

---

## 🔗 Tích hợp Tự Động Hoá Data (n8n / API Developer)
Dùng máy chủ Python tự tạo này làm linh hồn cho Flow n8n, cắn trọn bất kể ứng dụng gì như Discord hay Facebook. Công thức Post API:

- **Phương hướng:** `POST`
- **Đường dẫn:** `http://localhost:8000/predict` (hoặc `http://host.docker.internal:8000/predict`)
- **Tên Key File Upload:** `audio` *(Rất quan trọng, bắt buộc tên khoá này mới bắt được Binary WebM)*
- **Response Trả Về Dễ Phân Tích (JSON):**
```json
{
  "language": "ja",
  "confidence": 0.9984,
  "transcript": "こんにちは"
}
```
