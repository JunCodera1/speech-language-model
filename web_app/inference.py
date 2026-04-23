import os
import torch
import speechbrain as sb
from hyperpyyaml import load_hyperpyyaml
from speechbrain.utils.checkpoints import Checkpointer

class SpeechLanguageIdentifier:
    def __init__(self, hparams_file, overrides=""):
        with open(hparams_file) as fin:
            self.hparams = load_hyperpyyaml(fin, overrides)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Biến model vào trạng thái Đánh giá Eval (Cắt đứt Backprop)
        self.embedding_model = self.hparams["embedding_model"].to(self.device).eval()
        self.classifier = self.hparams["classifier"].to(self.device).eval()
        self.compute_features = self.hparams["compute_features"].to(self.device)
        if "mean_var_norm" in self.hparams:
            self.mean_var_norm = self.hparams["mean_var_norm"].to(self.device)
            self.has_norm = True
        else:
            self.has_norm = False
            
        print("Trạng thái Model:", self.device)
        self.checkpointer = Checkpointer(
            checkpoints_dir=self.hparams["save_folder"],
            recoverables={
                "embedding_model": self.embedding_model,
                "classifier": self.classifier
            }
        )
        self.checkpointer.recover_if_possible()
        
        # Bộ nhãn ngôn ngữ như bản Mapping
        self.languages = ["vi", "ja", "ko", "zh", "en"]

    def predict(self, wav_tensor):
        # Thiết lập hình dáng Input: [1, Length]
        wav_tensor = wav_tensor.to(self.device)
        wav_lens = torch.tensor([1.0], device=self.device)
        
        with torch.no_grad():
            feats = self.compute_features(wav_tensor)
            if self.has_norm:
                feats = self.mean_var_norm(feats, wav_lens)
                
            embeddings = self.embedding_model(feats, wav_lens)
            predictions = self.classifier(embeddings).squeeze(1)
            
            # Hàm Softmax lấy mức độ tự tin Probability
            probs = torch.nn.functional.softmax(predictions, dim=-1)[0]
            max_idx = torch.argmax(probs).item()
            
            return self.languages[max_idx], probs[max_idx].item()
