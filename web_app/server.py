import os
import io
import torch
import torchaudio
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import sys
# Cấu hình đường dẫn root tới tận file web_app
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
from inference import SpeechLanguageIdentifier

app = FastAPI()

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_headers=["*"], allow_methods=["*"])

from transformers import pipeline

print("--- KHỞI ĐỘNG HỆ THỐNG MÁY CHỦ INFERENCE ---")
# Đọc mô hình từ file hparams ngoài thư mục cha
hparams_path = os.path.join(os.path.dirname(ROOT_DIR), "hparams.yaml")

# Trỏ quá trình chạy tạm thời ra thư mục cha để load đường dẫn relative trong hparams
_current = os.getcwd()
os.chdir(os.path.dirname(ROOT_DIR))

# Nạp Whisper ASR Model
print("Nạp mô hình Nhận diện Văn Bản OpenAI Whisper (Small)...")
device_id = 0 if torch.cuda.is_available() else -1
asr_pipe = pipeline(
    "automatic-speech-recognition", 
    model="openai/whisper-small", 
    device=device_id
)
model = SpeechLanguageIdentifier(hparams_path)
os.chdir(_current)

print("--- HOÀN TẤT. SẴN SÀNG PHỤC VỤ TRỰC TUYẾN ---")

@app.post("/predict")
async def predict_language(audio: UploadFile = File(...)):
    try:
        # Nhận diện âm thanh từ gói WebM hoặc OGG do trình duyệt gửi
        audio_bytes = await audio.read()
        
        import subprocess
        # Lưu đệm tạm ra file ẩn để FFMPEG xử lý sạch
        temp_webm = "temp_audio.webm"
        temp_wav = "temp_audio.wav"
        
        with open(temp_webm, "wb") as f:
            f.write(audio_bytes)
            
        # Bọc FFMPEG chống đứng luồng: Chuyển thẳng về 16000Hz Mono
        subprocess.run(["ffmpeg", "-y", "-i", temp_webm, "-ac", "1", "-ar", "16000", temp_wav], 
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                       
        # Dùng thư viện SoundFile thuần tuý để nạp file WAV (tránh Crash Torchaudio Backend)
        import soundfile as sf
        import torch
        sig_np, sr = sf.read(temp_wav, dtype='float32')
        sig = torch.FloatTensor(sig_np).unsqueeze(0)
        
        lang, conf = model.predict(sig)
        
        # --- BƯỚC 2: GỠ BĂNG VĂN BẢN (WHISPER ASR) ---
        lang_to_whisper = {
            "vi": "vietnamese", "en": "english", 
            "ja": "japanese", "ko": "korean", "zh": "chinese"
        }
        whisper_lang = lang_to_whisper.get(lang, "english")
        
        try:
            asr_result = asr_pipe(
                {"raw": sig_np, "sampling_rate": 16000},
                generate_kwargs={"language": whisper_lang}
            )
            transcript = asr_result["text"].strip()
        except Exception as e_asr:
            print("Lỗi Whisper:", e_asr)
            transcript = "[Không thể nhận diện văn bản]"
        
        return {
            "language": lang, 
            "confidence": conf,
            "transcript": transcript
        }
    except Exception as e:
        print("Crash:", e)
        return JSONResponse(status_code=500, content={"message": str(e)})

# Treo toàn bộ thư mục static chứa HTML/CSS lên root "/"    
app.mount("/", StaticFiles(directory=os.path.join(ROOT_DIR, "static"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
