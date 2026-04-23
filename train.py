import os
import sys
import torch
import torchaudio
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml

# ============================================================================
# 1. ĐỊNH NGHĨA CLASS LanguageIDBrain
# Kế thừa từ class Brain của SpeechBrain để tự động hóa vòng lặp huấn luyện.
# ============================================================================
class LanguageIDBrain(sb.Brain):
    def on_stage_start(self, stage, epoch=None):
        self.correct_preds = 0
        self.total_preds = 0

    def compute_forward(self, batch, stage):
        """
        Luồng truyền xuôi (Forward pass)
        Hàm này nhận dữ liệu đầu vào (âm thanh) và trả về xác suất dự đoán ngôn ngữ.
        """
        # Đẩy dữ liệu vào thiết bị đang dùng (CPU/GPU)
        batch = batch.to(self.device)
        
        # Bóc tách thuộc tính âm thanh (sig) ra khỏi batch
        # wavs: Tensor chứa các mẫu âm thanh thô
        # wav_lens: Độ dài tương đối của mỗi đoạn âm thanh trong lô
        wavs, wav_lens = batch.sig
        
        # [QUAN TRỌNG] Khắc phục lỗi BatchNorm1d (Expected more than 1 value per channel)
        # Các lớp Pooling của ECAPA nén thời gian về 1. Nếu vô tình lọt 1 batch chỉ có 1 file
        # thì PyTorch KHÔNG THỂ tính phương sai. Nhân đôi file đó lên là giải pháp trick an toàn nhất!
        if stage == sb.Stage.TRAIN and wavs.shape[0] == 1:
            wavs = torch.cat([wavs, wavs], dim=0)
            wav_lens = torch.cat([wav_lens, wav_lens], dim=0)
        
        # Bước 1. Trích xuất đặc trưng
        # Chuyển đổi tín hiệu âm thanh thô thành phổ Mel-filterbanks (80 chiều)
        feats = self.modules.compute_features(wavs)

        # Bước 2. Tăng cường dữ liệu (Data Augmentation)
        # Để mô hình chịu nhiễu tốt hơn, ta áp dụng Augmentation.
        # Lưu ý: Chỉ áp dụng bước này khi đang Huấn luyện (TRAIN)
        if stage == sb.Stage.TRAIN:
            if hasattr(self.hparams, "augmentation"):
                feats = self.hparams.augmentation(feats)

        # Bước 3. Truyền qua mô hình cốt lõi ECAPA-TDNN
        # Model này sẽ trích xuất vector đặc trưng (embedding) đại diện cho toàn bộ câu nói
        embeddings = self.modules.embedding_model(feats, wav_lens)

        # Bước 4. Truyền qua bộ Phân loại (Classifier)
        # Chuyển đổi vector đặc trưng (192 chiều) thành 5 mức xác suất cho 5 ngôn ngữ
        predictions = self.modules.classifier(embeddings)
        
        return predictions

    def compute_objectives(self, predictions, batch, stage):
        """
        Hàm Mục tiêu (Loss function)
        Kiểm tra dự đoán của mô hình so với nhãn thực tế để tính toán sai số (Loss).
        """
        # Nhãn gốc đã được CategoricalEncoder chuyển thành số nguyên (integer)
        label, _ = batch.lang_encoded
        
        # Khớp với trick nhân đôi file bên compute_forward để vượt rào BatchNorm1d
        if stage == sb.Stage.TRAIN and label.shape[0] == 1:
            label = torch.cat([label, label], dim=0)
        
        # Loại bỏ các chiều dư thừa của Tensor predictions
        # predictions hiện tại có kích thước là (batch_size, 1, out_neurons)
        # Ta cần squeeze để bỏ chiều giữa, biến nó thành (batch_size, out_neurons)
        predictions = predictions.squeeze(1)
        
        # Tương tự với label, nó có kích thước (batch_size, 1)
        # Ta biến nó thành mảng 1D (batch_size,) cho khớp với chuẩn NLL Loss (compute_cost)
        label = label.squeeze(1)

        # Tính toán chi phí hàm mất mát (Negative Log-Likelihood Loss)
        loss = self.hparams.compute_cost(predictions, label)

        predicted_classes = torch.argmax(predictions, dim=-1)
        self.correct_preds += (predicted_classes == label).sum().item()
        self.total_preds += label.shape[0]

        return loss

    def on_stage_end(self, stage, stage_loss, epoch):
        """
        Hàm tự động chạy khi kết thúc mỗi giai đoạn theo từng Epoch (Train, Valid, Test)
        Dùng để in ra màn hình các thông số theo dõi dễ dàng hơn.
        """
        stage_acc = (self.correct_preds / self.total_preds) * 100 if hasattr(self, "total_preds") and self.total_preds > 0 else 0.0
        
        if stage == sb.Stage.TRAIN:
            # Lưu lại stage_loss của tập Train để in ở bước kiểm tra Valid
            self.train_loss = stage_loss
            self.train_acc = stage_acc
        elif stage == sb.Stage.VALID:
            # Hạ ga Learning Rate dựa trên Valid Loss
            old_lr, new_lr = self.hparams.lr_annealing(stage_loss)
            sb.nnet.schedulers.update_learning_rate(self.optimizer, new_lr)
            
            # Bổ sung cơ chế getattr chống Crash 100% khi tham số Train chưa kịp lưu
            safe_train_loss = getattr(self, "train_loss", 0.0)
            safe_train_acc = getattr(self, "train_acc", 0.0)
            
            print(f"Epoch {epoch} hoàn tất | Khoá LR: {old_lr:.6f} -> {new_lr:.6f}")
            print(f"  - Train Loss: {safe_train_loss:.4f} (Acc: {safe_train_acc:.2f}%)")
            print(f"  - Valid Loss: {stage_loss:.4f} (Acc: {stage_acc:.2f}%)")
            
            # Tự động lưu checkpoint sau mỗi epoch
            self.checkpointer.save_and_keep_only(
                meta={"epoch": epoch, "valid_loss": stage_loss},
                min_keys=["valid_loss"], # Giữ lại các checkpoint có valid_loss thấp nhất
            )
        elif stage == sb.Stage.TEST:
            print(f"=========================================")
            print(f"Kết quả Test cuối cùng | Test Loss: {stage_loss:.4f} (Acc: {stage_acc:.2f}%)")
            print(f"=========================================")


# ============================================================================
# 2. HÀM CHUẨN BỊ DỮ LIỆU TỪ 3 FILE CSV VÀ KHỞI TẠO ENCODER
# ============================================================================
def dataio_prepare(hparams):
    """
    Hàm này khởi tạo tập dữ liệu (DynamicItemDataset) và dùng CategoricalEncoder ánh xạ chữ -> số.
    """
    from speechbrain.dataio.dataset import DynamicItemDataset
    from speechbrain.dataio.encoder import CategoricalEncoder
    
    # 2.1 Khởi tạo lớp CategoricalEncoder
    # Bộ mã hóa này sẽ tự động chuyển đổi từ khóa text ("vi", "en") thành các index (0, 1, ...)
    lang_encoder = CategoricalEncoder()
    
    # Khai báo đường dẫn và nạp vào Dataset
    datasets = {}
    data_info = {
        "train": hparams["train_annotation"],
        "valid": hparams["valid_annotation"],
        "test": hparams["test_annotation"],
    }
    
    for split, path in data_info.items():
        datasets[split] = DynamicItemDataset.from_csv(path)
    
    # 2.2 Duyệt file Dataset Train để update toàn bộ danh sách 5 ngôn ngữ cho Encoder
    # Hệ thống sẽ quét cột "language" trong file train.csv của bạn
    lang_encoder.update_from_didataset(datasets["train"], output_key="language")

    # In ra báo cáo ánh xạ để bạn dán vào đồ án
    print("-----------------------------------------")
    print("Bảng ánh xạ Ngôn ngữ của CategoricalEncoder:")
    for lang_text, lang_id in lang_encoder.lab2ind.items():
        print(f" - {lang_text} : {lang_id}")
    print("-----------------------------------------")
    
    # 2.3 Hàm tải âm thanh động Training (Cắt Random 15s để tăng dữ liệu)
    @sb.utils.data_pipeline.takes("wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline_train(wav):
        import random
        sig = sb.dataio.dataio.read_audio(wav)
        max_limit = 240000
        if sig.shape[0] > max_limit:
            start = random.randint(0, sig.shape[0] - max_limit)
            sig = sig[start : start + max_limit]
        return sig

    # 2.3.1 Hàm tải âm thanh động Valid/Test (Luôn cắt khúc giữa để đánh giá công bằng)
    @sb.utils.data_pipeline.takes("wav")
    @sb.utils.data_pipeline.provides("sig")
    def audio_pipeline_eval(wav):
        sig = sb.dataio.dataio.read_audio(wav)
        max_limit = 240000
        if sig.shape[0] > max_limit:
            # Lấy đúng khúc giữa của audio
            start = (sig.shape[0] - max_limit) // 2
            sig = sig[start : start + max_limit]
        return sig
    
    # 2.4 Hàm tự động dịch Nhãn ngôn ngữ (text -> vector số integer) theo thời gian thực
    @sb.utils.data_pipeline.takes("language")
    @sb.utils.data_pipeline.provides("lang_encoded")
    def label_pipeline(language):
        # encode_label chuyển text ("vi") thành integer id
        encoded_idx = lang_encoder.encode_label(language)
        # Trả về thành định dạng Torch Tensor 1 chiều (hỗ trợ quá trình Training PyTorch)
        return torch.LongTensor([encoded_idx])

    # 2.5 Gắn (add) các pipeline hàm xử lý linh hoạt vào tất cả bộ dữ liệu (Train, Valid, Test)
    for split in datasets:
        # Áp dụng hàm cắt Random cho Train, và hàm cắt Chính giữa cho Dev/Test
        if split == "train":
            datasets[split].add_dynamic_item(audio_pipeline_train)
        else:
            datasets[split].add_dynamic_item(audio_pipeline_eval)
            
        datasets[split].add_dynamic_item(label_pipeline)
        
        # Cực kỳ quan trọng: Thiết lập các khóa dữ liệu "Keys" mà mỗi Batch thực cần có
        datasets[split].set_output_keys(["id", "sig", "lang_encoded"])
        
    return datasets, lang_encoder


# ============================================================================
# 3. CHƯƠNG TRÌNH CHÍNH TỐI ƯU NHẤT (MAIN ENTRY POINT)
# ============================================================================
if __name__ == "__main__":
    # Đọc đối số truyền vào từ dòng lệnh
    # Bạn sẽ chạy file bằng lệnh terminal: python train.py hparams.yaml
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])
    
    # Dùng siêu thư viện hyperpyyaml để nạp file text cấu hình thành Python Dictionary
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Tự động tạo thư mục output_folder chứa Checkpoint mà bạn đã định nghĩa
    sb.create_experiment_directory(
        experiment_directory=hparams["output_folder"],
        hyperparams_to_save=hparams_file,
        overrides=overrides,
    )

    # Giải nén ra hệ thống Datasets và Encoder
    datasets, lang_encoder = dataio_prepare(hparams)

    from speechbrain.utils.checkpoints import Checkpointer
    from speechbrain.utils.epoch_loop import EpochCounter
    
    # Khởi tạo bộ đếm Epoch chuyên dụng của SpeechBrain (giúp resume chính xác từ epoch bị đứt quãng)
    epoch_counter = EpochCounter(limit=hparams["number_of_epochs"])
    
    # BẮT BUỘC: Khai báo bộ Checkpointer để lưu model và tự động Resume khi có sự cố
    checkpointer = Checkpointer(
        checkpoints_dir=hparams["save_folder"],
        recoverables={
            "embedding_model": hparams["embedding_model"],
            "classifier": hparams["classifier"],
            "counter": epoch_counter, # Quan trọng: Thêm counter vào để phục hồi số Epoch
            "lr_annealing": hparams["lr_annealing"], # Lịch trình Learning Rate
        }
    )

    # Khởi tạo mô hình Lõi Brain
    # Nó kết nối bộ Optimizers, Các Mạng modules AI, và Cấu hình params ở chung 1 nơi
    lang_id_brain = LanguageIDBrain(
        modules=hparams["modules"],
        opt_class=hparams["opt_class"],
        hparams=hparams,
        run_opts=run_opts,
        checkpointer=checkpointer,
    )

    # Bắt đầu vòng lặp quá trình Training gọi từ class Brain
    print("\n>> Bắt đầu Khởi chạy hệ thống Huấn luyện (TRAINING) <<\n")
    
    # Bộ đếm epoch_counter đã được cấu hình ở bên trên và liên kết với Checkpointer
    # để hỗ trợ tự động Resume (chạy tiếp) từ điểm Kaggle/Colab bị dừng.

    from speechbrain.dataio.sampler import DynamicBatchSampler

    # Kỹ thuật DynamicBatchSampler: Tối ưu bộ nhớ cực biên bằng cách nhóm âm thanh 
    # có cùng độ dài vào cùng một batch cục bộ. Đảm bảo toàn vẹn dữ liệu gốc 100% không suy giảm.
    # max_batch_length quy định tổng thời lượng (giây) tối đa cho phép trong mỗi batch.
    max_sec = 60 # 60 giây tổng thời lượng sẽ luôn luôn an toàn cho VRAM 4GB
    
    # (lambda x: min(float(x["length"]), 15.0) đảm bảo Batch luôn có lượng file >= 4)
    train_sampler = DynamicBatchSampler(
        datasets["train"],
        max_batch_length=max_sec,
        num_buckets=30,
        length_func=lambda x: min(float(x["length"]), 15.0),
        shuffle=True,
        drop_last=True,
    )
    valid_sampler = DynamicBatchSampler(
        datasets["valid"],
        max_batch_length=max_sec,
        num_buckets=30,
        length_func=lambda x: min(float(x["length"]), 15.0),
        shuffle=False,
    )
    test_sampler = DynamicBatchSampler(
        datasets["test"],
        max_batch_length=max_sec,
        num_buckets=30,
        length_func=lambda x: min(float(x["length"]), 15.0),
        shuffle=False,
    )

    lang_id_brain.fit(
        epoch_counter=epoch_counter,
        train_set=datasets["train"],
        valid_set=datasets["valid"],
        train_loader_kwargs={"batch_sampler": train_sampler, "num_workers": 0},
        valid_loader_kwargs={"batch_sampler": valid_sampler, "num_workers": 0},
    )
    
    # Kết thúc huấn luyện, dùng tham số model tốt nhất hiện giờ chạy nghiệm thu Evaluation
    print("\n>> Bắt đầu Đánh giá trên tập Kiểm Thử (TEST) <<")
    lang_id_brain.evaluate(
        test_set=datasets["test"],
        test_loader_kwargs={"batch_sampler": test_sampler, "num_workers": 0}
    )