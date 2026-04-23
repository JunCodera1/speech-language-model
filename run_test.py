import sys
import torch
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml

# Import hàm chuẩn bị dữ liệu và lớp Brain từ file train gốc của bạn
from train import LanguageIDBrain, dataio_prepare

class TestBrain(LanguageIDBrain):
    """
    Lớp được kế thừa riêng để phục vụ Kiểm thử (Testing)
    Việc này giúp theo dõi và xuất Độ chính xác (Accuracy %) ra màn hình rõ ràng
    MÀ KHÔNG CẦN chỉnh sửa file train.py cũ
    """
    def on_stage_start(self, stage, epoch=None):
        self.correct_preds = 0
        self.total_preds = 0

    def compute_objectives(self, predictions, batch, stage):
        label, _ = batch.lang_encoded
        # Fix lỗi chuẩn hoá phân batch
        if stage == sb.Stage.TRAIN and label.shape[0] == 1:
            label = torch.cat([label, label], dim=0)

        predictions = predictions.squeeze(1)
        label = label.squeeze(1)

        loss = self.hparams.compute_cost(predictions, label)

        # Tính tổng số dự đoán đúng
        predicted_classes = torch.argmax(predictions, dim=-1)
        self.correct_preds += (predicted_classes == label).sum().item()
        self.total_preds += label.shape[0]

        return loss

    def on_stage_end(self, stage, stage_loss, epoch):
        if stage == sb.Stage.TEST:
            stage_acc = (self.correct_preds / self.total_preds) * 100 if self.total_preds > 0 else 0.0
            print(f"\n=========================================")
            print(f"BÁO CÁO KẾT QUẢ ĐÁNH GIÁ (TESTING)")
            print(f"=========================================")
            print(f" - Test Loss (Sai số):      {stage_loss:.4f}")
            print(f" - Độ chính xác (Accuracy): {stage_acc:.2f}%")
            print(f" - Số lượng file thử nghiệm:{self.total_preds}")
            print(f"=========================================\n")

if __name__ == "__main__":
    print("Khởi tạo hệ thống Test Accuracy...")
    
    # Nạp cấu hình từ hparams
    hparams_file, run_opts, overrides = sb.parse_arguments(sys.argv[1:])
    with open(hparams_file) as fin:
        hparams = load_hyperpyyaml(fin, overrides)

    # Giải nén ra hệ thống Datasets
    datasets, lang_encoder = dataio_prepare(hparams)

    from speechbrain.utils.checkpoints import Checkpointer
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
        run_opts=run_opts,
        checkpointer=checkpointer,
    )

    print("Đang nạp mô hình tốt nhất từ Checkpoint:", hparams["save_folder"])
    # Việc gọi Hàm Evaluate dưới đây sẽ kèm theo Recover trọng số
    brain.checkpointer.recover_if_possible(min_key="valid_loss")
    
    from speechbrain.dataio.sampler import DynamicBatchSampler
    test_sampler = DynamicBatchSampler(datasets["test"], max_batch_length=60, num_buckets=30, length_func=lambda x: min(float(x["length"]), 15.0), shuffle=False)

    print("\n>> Bắt đầu Đánh giá trên tập Kiểm Thử (TEST) <<")
    brain.evaluate(test_set=datasets["test"], test_loader_kwargs={"batch_sampler": test_sampler, "num_workers": 0})
