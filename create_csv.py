import os
import csv
import random
import wave

# Xác định thư mục thư mục dữ liệu động (dataset nằm cùng cấp với file script này)
import os
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(CURRENT_DIR, "dataset")
LANGUAGES = ["en", "vi", "zh", "ja", "ko"]

TRAIN_RATIO = 0.8
DEV_RATIO = 0.1
TEST_RATIO = 0.1

def get_audio_length(file_path):
    """Sử dụng wave (thư viện mặc định của Python) để lấy thời lượng file wav (tính bằng giây)"""
    with wave.open(file_path, 'r') as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        return frames / float(rate)

def create_csv():
    # CẢI TIẾN 1: Sử dụng dictionary để lưu trữ dữ liệu riêng theo từng ngôn ngữ
    lang_data = {lang: [] for lang in LANGUAGES}

    # 2. Lấy danh sách tất cả các file cần xử lý trước để tính tổng tiến độ
    files_to_process = []
    for lang in LANGUAGES:
        lang_dir = os.path.join(DATA_ROOT, lang)
        if not os.path.exists(lang_dir):
            print(f"Cảnh báo: Không tìm thấy thư mục {lang_dir}")
            continue
        
        for file_name in os.listdir(lang_dir):
            if file_name.endswith(".wav"):
                files_to_process.append((lang, file_name, os.path.join(lang_dir, file_name)))

    total_files = len(files_to_process)
    print(f"Tổng số file wav cần định vị: {total_files}")
    if total_files == 0:
        print("Không có file dữ liệu nào được cấu hình.")
        return

    processed_count = 0
    short_files_dropped = 0
    
    # Xử lý từng file âm thanh
    for lang, file_name, file_path in files_to_process:
        # Tạo ID duy nhất (Ví dụ: English_en_001)
        file_id = f"{lang}_{file_name.replace('.wav', '')}"
        
        # Lấy độ dài âm thanh
        try:
            length = get_audio_length(file_path)
            
            # CẢI TIẾN 2: Lọc rác - Bỏ qua file âm thanh quá ngắn (< 2 giây)
            if length < 2.0:
                short_files_dropped += 1
                processed_count += 1
                continue
                
            abs_path = os.path.abspath(file_path)
            # Phân nhóm đúng file vào ngôn ngữ của nó
            lang_data[lang].append([file_id, f"{length:.2f}", abs_path, lang])
            
        except Exception as e:
            print(f"\nLỗi đọc file {file_path}: {e}")
            
        processed_count += 1
        if processed_count % 100 == 0 or processed_count == total_files:
            percent = (processed_count / total_files) * 100
            print(f"Tiến độ: {processed_count}/{total_files} file ({percent:.2f}%)", end='\r', flush=True)

    print(f"\nĐã đọc xong! Đã DỌN DẸP và xoá bỏ {short_files_dropped} file âm thanh quá ngắn (< 2s).")

    train_data = []
    dev_data = []
    test_data = []

    print("\n--- BÁO CÁO PHÂN BỔ DỮ LIỆU ---")
    # CẢI TIẾN 1 (Tiếp): Chia tỉ lệ chuẩn 80/10/10 TRÊN TỪNG NGÔN NGỮ
    for lang in LANGUAGES:
        data_of_lang = lang_data[lang]
        if not data_of_lang:
            continue
            
        # Xóc ngẫu nhiên trên nhóm nội bộ của ngôn ngữ này
        random.shuffle(data_of_lang)
        
        total_lang = len(data_of_lang)
        train_end = int(total_lang * TRAIN_RATIO)
        dev_end = train_end + int(total_lang * DEV_RATIO)

        train_data.extend(data_of_lang[:train_end])
        dev_data.extend(data_of_lang[train_end:dev_end])
        test_data.extend(data_of_lang[dev_end:])
        
        print(f"[{lang.upper()}] Tổng: {total_lang} file -> Train: {train_end} | Dev: {dev_end - train_end} | Test: {total_lang - dev_end}")
    print("--------------------------------")

    # MỘT LẦN NỮA: Xóc ngẫu nhiên tổng hợp để mô hình không học theo thứ tự (A,A,A...,B,B... -> Không tốt)
    random.shuffle(train_data)
    random.shuffle(dev_data)
    random.shuffle(test_data)

    # 5. Hàm ghi ra file CSV
    def write_to_csv(filename, data):
        with open(filename, mode='w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # Ghi Header bắt buộc của SpeechBrain
            writer.writerow(['ID', 'length', 'wav', 'language'])
            writer.writerows(data)
        print(f"Đã tạo {filename} với {len(data)} mẫu âm thanh (Sạch).")

    # Tiến hành ghi 3 file
    write_to_csv('train.csv', train_data)
    write_to_csv('dev.csv', dev_data)
    write_to_csv('test.csv', test_data)

if __name__ == "__main__":
    create_csv()