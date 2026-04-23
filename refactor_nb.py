import json
import os

with open("create_csv.py", "r", encoding="utf-8") as f:
    create_csv_code = f.read()
    # Path correction for Kaggle notebook
    create_csv_code = create_csv_code.replace(
        'DATA_ROOT = os.path.join(CURRENT_DIR, "dataset")', 
        'DATA_ROOT = "/kaggle/input/datasets/phanminhtintrn/speech-dataset/dataset"'
    )

with open("train.py", "r", encoding="utf-8") as f:
    train_code = f.read()

with open("hparams.yaml", "r", encoding="utf-8") as f:
    hparams_code = f.read()

with open("run_test.py", "r", encoding="utf-8") as f:
    test_code = f.read()

notebook = {
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": []
}

def make_md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split('\n')]}

def make_code(code):
    return {"cell_type": "code", "metadata": {}, "source": [line + "\n" for line in code.split('\n')], "outputs": [], "execution_count": None}

# ==================== NOTEBOOK ASSEMBLY ====================

notebook["cells"].append(make_md("# 🎙️ ĐỒ ÁN NHẬN DIỆN 5 NGÔN NGỮ (SpeechBrain & ECAPA-TDNN)\n\nNotebook này được sắp xếp thành một Pipeline chuẩn A-Z, từ khâu làm sạch dữ liệu ngẫu nhiên, trực quan hóa chất lượng dataset, cho đến huấn luyện (tự động lưu checkpoint) và trích xuất độ chính xác."))

notebook["cells"].append(make_md("## 1. ⚙️ Cài đặt Môi trường\nCài đặt SpeechBrain và HyperpyYAML để vận hành lõi AI nhận diện giọng nói."))
notebook["cells"].append(make_code("!pip install speechbrain hyperpyyaml"))

notebook["cells"].append(make_md("## 2. 📝 Cấu hình Thuật Toán (Tạo tệp hệ thống)\nTrong phần này, ta sẽ dùng lệnh `%%writefile` để xuất các bộ code Python tinh chỉnh thẳng vào môi trường Kaggle."))

notebook["cells"].append(make_md("### 2.1 Cấu hình Siêu Tham Số (hparams.yaml)"))
notebook["cells"].append(make_code("%%writefile hparams.yaml\n" + hparams_code.strip()))

notebook["cells"].append(make_md("### 2.2 Thuật toán Tạo Dataset Sạch (create_csv.py)\nĐã được tinh chỉnh để **loại bỏ các file âm thanh siêu ngắn (<2 giây)** và bảo đảm **cân bằng tỷ lệ chia 80/10/10 ngẫu nhiên** trên TỪNG NGÔN NGỮ."))
notebook["cells"].append(make_code("%%writefile create_csv.py\n" + create_csv_code.strip()))

notebook["cells"].append(make_md("### 2.3 Hệ thống Đào tạo & EpochCounter (train.py)\nĐược nâng cấp để in log thông số trực tiếp kèm theo % Accuracy sau mỗi quy trình Train/Valid. Có tích hợp Auto-Resume nhận diện Checkpoint."))
notebook["cells"].append(make_code("%%writefile train.py\n" + train_code.strip()))

notebook["cells"].append(make_md("## 3. 🧹 Chuẩn hoá Dữ Liệu và Phân Tích Trực Quan (Data Visualization)\nChúng ta sẽ khởi chạy việc tạo 3 file CSV tập huấn. Sau đó sử dụng Seaborn để chứng minh độ sạch và mức cân bằng của Dữ liệu."))
notebook["cells"].append(make_code("!python create_csv.py"))

viz_code = """import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='pastel')

try:
    train_df = pd.read_csv('train.csv')
    dev_df = pd.read_csv('dev.csv')
    test_df = pd.read_csv('test.csv')
    
    train_df['split'] = 'Train (80%)'
    dev_df['split'] = 'Dev (10%)'
    test_df['split'] = 'Test (10%)'
    
    all_df = pd.concat([train_df, dev_df, test_df], ignore_index=True)
    all_df['length'] = all_df['length'].astype(float)
    print(f'✅ Tập dữ liệu đã được làm sạch xuất sắc! Tổng: {len(all_df)} tệp tin âm thanh hợp lệ.')
    
    plt.figure(figsize=(15, 6))
    
    # Biểu đồ 1: Sự kiện phân chia đồng đều
    plt.subplot(1, 2, 1)
    ax = sns.countplot(data=all_df, x='language', hue='split', order=all_df['language'].value_counts().index)
    plt.title('PHÂN BỔ TỶ LỆ TRÊN TỪNG NGÔN NGỮ', fontweight='bold', fontsize=12)
    plt.xlabel('Ngôn ngữ')
    plt.ylabel('Số lượng file')
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height), ha='center', va='bottom', fontsize=9)
            
    # Biểu đồ 2: Kiểm định không còn file Rác (<2.0s)
    plt.subplot(1, 2, 2)
    sns.boxplot(data=all_df, x='language', y='length', palette="Set2")
    plt.title('KIỂM ĐỊNH LỌC NHIỄU CHIỀU DÀI FILE', fontweight='bold', fontsize=12)
    plt.xlabel('Ngôn ngữ')
    plt.ylabel('Thời lượng (giây)')
    
    plt.tight_layout()
    plt.show()
    
except Exception as e:
    print('Lỗi nạp đồ thị:', e)"""
notebook["cells"].append(make_code(viz_code))

notebook["cells"].append(make_md("## 4. 🚀 Kích Hoạt Huấn Luyện (Training Phase)\nDo ta đã cài Checkpointer, khi chạy dòng lệnh dưới đây mô hình sẽ tự động nối nghiệp đứt gánh của lần train lỗi trước đó (Nếu bạn tái sử dụng `save/`). Nếu đây là mô hình mới đẻ, nó bắt đầu học từ đầu."))
notebook["cells"].append(make_code("!python train.py hparams.yaml"))

notebook["cells"].append(make_md("## 5. 🎯 Chấm Điểm Nhanh Chóng (Validation Test)\nKhi không muốn chạy toàn bộ luồng Training nặng nề, bạn có thể nén khối mã phụ tệp `run_test.py` dưới đây để truy vấn độc lập Checkpoint tốt nhất hiện có chỉ để ra điểm số Accuracy trên tập Test."))
notebook["cells"].append(make_code("%%writefile run_test.py\n" + test_code.strip()))
notebook["cells"].append(make_code("!python run_test.py hparams.yaml"))

with open("/run/media/jun/999d1d27-a5c5-4898-bdf4-179df4856a87/language-model/notebook816695fa3c.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Xong!")
