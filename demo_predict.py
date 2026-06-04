import sys
import torch
import soundfile as sf
import os

# Liên kết động vào Web App để bắt Mạng lưới
sys.path.append(os.path.join(os.getcwd(), "web_app"))
from inference import SpeechLanguageIdentifier
from transformers import pipeline

import warnings
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Sử dụng lỗi: python demo_predict.py <file.wav>")
        sys.exit(1)
        
    audio_path = sys.argv[1]
    
    print("\n--- [1] NẠP MÔ HÌNH PHÁT HIỆN NGÔN NGỮ (AI KỲ CỰU) ---")
    model = SpeechLanguageIdentifier("hparams.yaml")
    
    print("\n--- [2] NẠP MÔ HÌNH GỠ BĂNG (WHISPER ASR) ---")
    device_id = 0 if torch.cuda.is_available() else -1
    asr_pipe = pipeline(
        "automatic-speech-recognition", 
        model="openai/whisper-small", 
        device=device_id
    )
    
    print(f"\n[+] BẮT ĐẦU XỬ LÝ: {os.path.basename(audio_path)}")
    sig_np, sr = sf.read(audio_path, dtype='float32')
    
    # Nạp mono
    if len(sig_np.shape) > 1:
        sig_np = sig_np.mean(axis=1)
        
    sig = torch.FloatTensor(sig_np).unsqueeze(0)
    
    print("\n>> BƯỚC 1: Dò Tần Số Ngôn Ngữ...")
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16 if device_type == "cpu" else torch.float16):
        lang, conf = model.predict(sig)
    
    print(f" ✅ Mã Ngôn Ngữ Phát Hiện: {lang.upper()}")
    print(f" ✅ Độ chắc chắn (Tự tin): {conf*100:.2f}%")
    
    print("\n>> BƯỚC 2: Rót Dữ liệu vào Whisper Gỡ băng...")
    lang_to_whisper = {
        "vi": "vietnamese", "en": "english", 
        "ja": "japanese", "ko": "korean", "zh": "chinese"
    }
    whisper_lang = lang_to_whisper.get(lang, "english")
    
    # Cấu hình buộc Whisper dịch nguyên bản ngữ cảnh theo quốc gia chỉ định chứ không Translate linh tinh
    asr_result = asr_pipe(
        {"raw": sig_np, "sampling_rate": 16000},
        generate_kwargs={"language": whisper_lang, "task": "transcribe"}
    )
    
    print("\n==========================================")
    print("📜 VĂN BẢN TRÍCH XUẤT RA: ")
    print(f" >> {asr_result['text'].strip()} <<")
    print("==========================================\n")
