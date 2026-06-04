import sys
import torch
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.utils.checkpoints import Checkpointer

from train import dataio_prepare
from run_test import TestBrain
import os

if __name__ == "__main__":
    print("--- CHUẨN BỊ MÔ HÌNH BFLOAT (HALF-PRECISION 16-BIT) ---")
    
    hparams_file = "hparams.yaml" if len(sys.argv) < 2 else sys.argv[1]
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin)

    datasets, lang_encoder = dataio_prepare(hparams)

    checkpointer = Checkpointer(
        checkpoints_dir=hparams["save_folder"],
        recoverables={
            "embedding_model": hparams["embedding_model"],
            "classifier": hparams["classifier"],
        }
    )

    brain = TestBrain(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        checkpointer=checkpointer,
    )

    print("1. Nạp bản gốc FP32 tốt nhất của ECAPA-TDNN...")
    brain.checkpointer.recover_if_possible(min_key="valid_loss")
    
    print("2. Chuyển đổi Khối lưu trữ (Weights) xuống chuẩn Half Precision...")
    # Bóp nhẹ trọng số chỉ còn 50% RAM
    import io
    def check_size(model):
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        return buffer.tell() / 1e6
        
    old_size = check_size(brain.modules.embedding_model)
    
    # Ép kiểu trọng số
    brain.modules.embedding_model.half()
    brain.modules.classifier.half()
    
    new_size = check_size(brain.modules.embedding_model)
    
    print(f" - Kích thước ECAPA-TDNN nguyên thuỷ:  {old_size:.2f} MB")
    print(f" - Kích thước ECAPA-TDNN chuẩn 16-Bit: {new_size:.2f} MB")
    print(f" => Tối ưu Dung Lượng Lõi thành công (-50% Disk Size)!")
    
    from speechbrain.dataio.sampler import DynamicBatchSampler
    test_sampler = DynamicBatchSampler(
        datasets["test"], 
        max_batch_length=60, 
        num_buckets=30, 
        length_func=lambda x: min(float(x["length"]), 15.0), 
        shuffle=False
    )

    print("\n[+] BẮT ĐẦU TEST ACCURACY TRÊN PHIÊN BẢN CẮT GIẢM FP16 [+]\n")
    
    # Bọc luồng Auto-Cast của PyTorch để tự động vá các mâu thuẫn Layer khi đưa dữ liệu vào
    # Bắt buộc ép chạy bằng CUDA để FP16 không bị rơi nhịp
    if torch.cuda.is_available():
        with torch.autocast(device_type="cuda", dtype=torch.float16):
             brain.evaluate(test_set=datasets["test"], test_loader_kwargs={"batch_sampler": test_sampler, "num_workers": 0})
    else:
        print("CẢNH BÁO: Tốc độ FP16 trên CPU sẽ gặp sự cố lệch Layer. Vui lòng sử dụng GPU để test hoặc test trên Web App thực tế!")
