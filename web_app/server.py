import os
import io
import json
import torch
import subprocess
import soundfile as sf
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

import sys
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
from inference import SpeechLanguageIdentifier

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_headers=["*"], allow_methods=["*"])

from transformers import pipeline

print("--- KHỞI ĐỘNG HỆ THỐNG MÁY CHỦ INFERENCE ---")
hparams_path = os.path.join(os.path.dirname(ROOT_DIR), "hparams.yaml")

_current = os.getcwd()
os.chdir(os.path.dirname(ROOT_DIR))

# Whisper BASE trên CPU — Cân bằng tốc độ và chất lượng (74M params)
print("Nạp mô hình Whisper (Base) trên CPU...")
asr_pipe = pipeline(
    "automatic-speech-recognition", 
    model="openai/whisper-base", 
    device=-1
)
model = SpeechLanguageIdentifier(hparams_path)
os.chdir(_current)
print("--- HOÀN TẤT. SẴN SÀNG PHỤC VỤ TRỰC TUYẾN ---")

# Cấu hình Audio
LANG_MAP = {"vi": "vietnamese", "en": "english", "ja": "japanese", "ko": "korean", "zh": "chinese"}
CHUNK_SEC = 30
MAX_LID_SEC = 10

def convert_to_wav(audio_bytes):
    """Chuyển đổi audio sang WAV 16kHz mono bằng FFmpeg"""
    temp_in = "temp_audio_in"
    temp_wav = "temp_audio.wav"
    with open(temp_in, "wb") as f:
        f.write(audio_bytes)
    subprocess.run(["ffmpeg", "-y", "-i", temp_in, "-ac", "1", "-ar", "16000", temp_wav],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sig_np, sr = sf.read(temp_wav, dtype='float32')
    return sig_np

def predict_language(sig_np):
    """Nhận diện ngôn ngữ bằng ECAPA-TDNN (GPU, 8ms)"""
    sig = torch.FloatTensor(sig_np).unsqueeze(0)
    max_samples = MAX_LID_SEC * 16000
    sig_lid = sig[:, :max_samples] if sig.shape[1] > max_samples else sig
    
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16 if device_type == "cpu" else torch.float16):
        lang, conf = model.predict(sig_lid)
    
    del sig_lid, sig
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return lang, conf

def transcribe_chunk(chunk_np, whisper_lang):
    """Gỡ băng 1 đoạn Audio bằng Whisper"""
    if len(chunk_np) < 1600:
        return ""
    result = asr_pipe(
        {"raw": chunk_np, "sampling_rate": 16000},
        generate_kwargs={"language": whisper_lang}
    )
    return result["text"].strip()

def is_hallucination(text):
    """Phát hiện ảo giác Whisper: câu lặp lại liên tục"""
    if not text or len(text) < 10:
        return False
    words = text.split()
    if len(words) < 4:
        return False
    for ngram_size in range(3, min(7, len(words) // 2 + 1)):
        seen = {}
        for i in range(len(words) - ngram_size + 1):
            phrase = " ".join(words[i:i + ngram_size])
            seen[phrase] = seen.get(phrase, 0) + 1
            if seen[phrase] >= 3:
                return True
    return False

# === ENDPOINT: Predict ngắn (cho mic streaming) ===
@app.post("/predict")
async def predict_short(audio: UploadFile = File(...)):
    try:
        audio_bytes = await audio.read()
        sig_np = convert_to_wav(audio_bytes)
        
        lang, conf = predict_language(sig_np)
        
        rms = float(np.sqrt(np.mean(sig_np ** 2)))
        transcript = ""
        if rms >= 0.01:
            whisper_lang = LANG_MAP.get(lang, "english")
            text = transcribe_chunk(sig_np, whisper_lang)
            if not is_hallucination(text):
                transcript = text
        
        return {"language": lang, "confidence": conf, "transcript": transcript}
    except Exception as e:
        print("Crash:", e)
        return JSONResponse(status_code=500, content={"message": str(e)})

# === ENDPOINT: Streaming Progress cho file dài ===
@app.post("/predict-stream")
async def predict_stream(audio: UploadFile = File(...)):
    async def generate():
        try:
            audio_bytes = await audio.read()
            
            yield f"data: {json.dumps({'step': 'convert', 'message': '🔄 Đang chuyển đổi định dạng...'})}\n\n"
            sig_np = convert_to_wav(audio_bytes)
            duration_sec = len(sig_np) / 16000
            
            rms = float(np.sqrt(np.mean(sig_np ** 2)))
            if rms < 0.01:
                yield f"data: {json.dumps({'step': 'done', 'transcript': '', 'message': '⚠️ Audio quá nhỏ'})}\n\n"
                return
            
            max_samples = CHUNK_SEC * 16000
            total_chunks = max(1, (len(sig_np) + max_samples - 1) // max_samples)
            all_text = []
            
            for idx, i in enumerate(range(0, len(sig_np), max_samples)):
                chunk = sig_np[i:i + max_samples]
                progress = int(((idx + 1) / total_chunks) * 100)
                
                chunk_lang, chunk_conf = predict_language(chunk)
                whisper_lang = LANG_MAP.get(chunk_lang, "english")
                
                yield f"data: {json.dumps({'step': 'transcribing', 'chunk': idx + 1, 'total': total_chunks, 'progress': progress, 'language': chunk_lang, 'confidence': chunk_conf, 'message': f'📝 [{chunk_lang.upper()}] Đoạn {idx+1}/{total_chunks}...'})}\n\n"
                
                text = transcribe_chunk(chunk, whisper_lang)
                
                if text and not is_hallucination(text):
                    all_text.append(text)
                    yield f"data: {json.dumps({'step': 'chunk_done', 'chunk': idx + 1, 'text': text, 'language': chunk_lang, 'progress': progress})}\n\n"
                elif text:
                    print(f"[FILTER] Ảo giác bị chặn tại chunk {idx+1}: {text[:60]}...")
            
            full_transcript = " ".join(all_text)
            yield f"data: {json.dumps({'step': 'done', 'transcript': full_transcript, 'message': '✅ Hoàn tất!'})}\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'step': 'error', 'message': str(e)})}\n\n"
    
    return StreamingResponse(generate(), media_type="text/event-stream")

app.mount("/", StaticFiles(directory=os.path.join(ROOT_DIR, "static"), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
