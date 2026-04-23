import json
import os

notebook = {
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4,
    "cells": []
}

def add_markdown(text):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.split("\n")]
    })

def add_code(code):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.split("\n")]
    })

add_markdown("# 📊 KIỂM ĐỊNH VÀ TRỰC QUAN HOÁ DỮ LIỆU ĐẦU VÀO (DATASET ANALYSIS)\nNotebook này được biên soạn rành mạch, chia khối rõ ràng nhằm phân tích chất lượng của bộ dữ liệu sau khi tiền xử lý. Biểu đồ sẽ chứng minh dữ liệu đã được cân bằng tỷ lệ (Balanced Splitting) và dọn rác thành công.")

add_code("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\nimport warnings\nwarnings.filterwarnings('ignore')\n\n# Thiết lập phong cách đồ thị đẹp\nsns.set_theme(style='whitegrid', palette='pastel')")

add_markdown("## 1. 📂 Tải và Tổng Hợp Dữ Liệu\nĐọc thông tin từ 3 file CSV đã được trích xuất (Train, Dev, Test) và gom nhóm chúng lại để lấy cái nhìn toàn cảnh.")

add_code("try:\n    train_df = pd.read_csv('train.csv')\n    dev_df = pd.read_csv('dev.csv')\n    test_df = pd.read_csv('test.csv')\n    \n    train_df['split'] = 'Train (80%)'\n    dev_df['split'] = 'Dev (10%)'\n    test_df['split'] = 'Test (10%)'\n    \n    # Nối cả 3 bộ vào nhau để vẽ biểu đồ tổng quát\n    all_df = pd.concat([train_df, dev_df, test_df], ignore_index=True)\n    print(f'✅ Tổng số mẫu âm thanh hợp lệ trong toàn bộ dự án: {len(all_df)} file')\n    display(all_df.head())\nexcept FileNotFoundError:\n    print('❌ Lỗi: Không tìm thấy file train.csv, dev.csv hoặc test.csv! Vui lòng chạy file create_csv.py trước.')")

add_markdown("## 2. ⚖️ Phân Phối Dữ Liệu Theo Ngôn Ngữ\nVẽ biểu đồ Cột (Bar Chart) để đối chiếu xem Tập Train/Dev/Test có được hệ thống chia cân bằng tuyệt đối trên từng thứ tiếng hay không.")

add_code("if 'all_df' in locals():\n    plt.figure(figsize=(12, 6))\n    ax = sns.countplot(data=all_df, x='language', hue='split', \n                       order=all_df['language'].value_counts().index)\n\n    plt.title('PHÂN BỔ SỐ LƯỢNG FILE THEO TỪNG NGÔN NGỮ VÀ TẬP DỮ LIỆU', fontsize=14, fontweight='bold')\n    plt.xlabel('Phân loại Ngôn ngữ', fontsize=12)\n    plt.ylabel('Số lượng file âm thanh (Count)', fontsize=12)\n    plt.legend(title='Tập dữ liệu')\n\n    # Ghi số liệu cụ thể lên đầu mỗi cột\n    for p in ax.patches:\n        height = p.get_height()\n        if height > 0:\n            ax.annotate(f'{int(height)}', (p.get_x() + p.get_width() / 2., height),\n                        ha='center', va='bottom', fontsize=10)\n    plt.show()")

add_markdown("## 3. ⏱ Khảo Sát Thời Lượng Âm Thanh (Audio Length)\nSử dụng Biểu đồ phân tán và Biểu đồ Hộp (Boxplot) để kiểm tra độ dài trung bình của các file âm thanh. Chứng minh rằng các file Rác/Nhập nháy (< 2 giây) đã hoàn toàn bị loại bỏ.")

add_code("if 'all_df' in locals():\n    plt.figure(figsize=(15, 6))\n\n    # Đồ thị 1: Boxplot xem độ dài trung bình của từng tiếng\n    plt.subplot(1, 2, 1)\n    sns.boxplot(data=all_df, x='language', y='length')\n    plt.title('PHÂN BỐ THỜI LƯỢNG ÂM THANH THEO NGÔN NGỮ', fontweight='bold')\n    plt.xlabel('Phân loại Ngôn ngữ')\n    plt.ylabel('Độ dài (giây)')\n\n    # Đồ thị 2: Biểu đồ Histogram xem mật độ tập trung\n    plt.subplot(1, 2, 2)\n    sns.histplot(all_df['length'], kde=True, bins=30, color='coral')\n    plt.title('MẬT ĐỘ PHÂN BỐ ĐỘ DÀI TOÀN TẬP DỮ LIỆU', fontweight='bold')\n    plt.xlabel('Độ dài (giây)')\n    plt.ylabel('Số lượng file')\n\n    plt.tight_layout()\n    plt.show()")

# Lưu file The notebook
with open("/run/media/jun/999d1d27-a5c5-4898-bdf4-179df4856a87/language-model/notebook816695fa3c.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print("Đã tạo Notebook thành công!")
