import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub
import os

# Bước 1: Tạo Lớp bọc (Wrapper) để tự động thêm chốt Lượng Tử Hoá (QuantStub)
class QuantizedModelWrapper(nn.Module):
    def __init__(self, original_model):
        super(QuantizedModelWrapper, self).__init__()
        # QuantStub làm nhiệm vụ ép kiểu Float32 (Đầu vào) thành dạng Int8 khi Data đi vào Mạng
        self.quant = QuantStub()
        self.model = original_model
        # DeQuantStub làm nhiệm vụ đổi ngược Int8 -> Float32 khi nhả kết quả cuối cùng
        self.dequant = DeQuantStub()
        
    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x

def perform_static_quantization(fp32_model, calibration_dataloader, backend='fbgemm'):
    """
    Thực hiện Post-Training Static Quantization (Lượng tử hoá tĩnh).
    :param fp32_model: Mạng Nơ ron gốc của PyTorch
    :param calibration_dataloader: Danh sách các Tensor (âm thanh) chuẩn dùng để hiệu chuẩn
    :param backend: Sử dụng 'qnnpack' cho RapsberryPi/Mobile/ARM. Dùng 'fbgemm' cho CPU PC/Server x86.
    """
    print(f"1. Chuẩn bị môi trường Quantization với engine [{backend}]...")
    # Bắt buộc ép model về CPU và chế độ Đánh Giá
    fp32_model.eval()
    fp32_model.to('cpu')
    torch.backends.quantized.engine = backend
    
    quant_wrapper = QuantizedModelWrapper(fp32_model)
    quant_wrapper.qconfig = torch.quantization.get_default_qconfig(backend)
    
    print("2. Chèn Observer (Cảm biến đo lường) vào mô hình...")
    # Lệnh này sẽ chèn các Tracker ngầm vào file chạy để phân tích biên độ Min/Max Tensor
    torch.quantization.prepare(quant_wrapper, inplace=True)
    
    print("3. Bắt đầu quá trình Hiệu chuẩn (Calibration) qua Input Data...")
    # CHÚ Ý QUAN TRỌNG: Quá trình này đòi hỏi phải truyền Data thật vào để Model "quan sát". Đoạn này không được Train!
    with torch.no_grad():
        count = 0
        for data in calibration_dataloader:
            quant_wrapper(data)
            count += 1
            if count % 10 == 0:
                print(f" - Đã nạp {count} batch hiệu chuẩn")
                
    print("4. Chuyển hoá Toán Học (Convert to INT8)...")
    # Biến đổi vĩnh viễn các trọng số (Weights) sang hệ Số Nguyên 8-bit
    torch.quantization.convert(quant_wrapper, inplace=True)
    print(">>> Hoàn tất Static Quantization! <<<")
    
    return quant_wrapper

# ==========================================
# CÁCH CHẠY THỬ MÁY (DÙNG CHO SPEECHBRAIN HOẶC BỘ MÁY BẤT KỲ)
# ==========================================
if __name__ == "__main__":
    print("--- DEMO TỐI ƯU HÓA MÔ HÌNH INT8 ---")
    
    # Đây là cục Dummy Model giả lập một khối Convolution cơ bản của AI
    dummy_model = nn.Sequential(
        nn.Conv1d(in_channels=80, out_channels=512, kernel_size=5),
        nn.ReLU()
    )
    
    # HIỆU CHUẨN: Rất quan trọng! Quantization Tĩnh bắt buộc phải có mẫu Dữ liệu thật để tính toán Scale/Zero_point
    # (Ở đây tạo 50 mẫu Âm thanh giả - Trong thực tế bạn nên lôi 50 file WebM thật từ tập Test đắp vào)
    sample_calibration_data = [torch.randn(1, 80, 100) for _ in range(50)]
    
    # Gọi thuật toán Bóp nén
    int8_model = perform_static_quantization(dummy_model, sample_calibration_data, backend='fbgemm')
    
    # ---------------------------------------
    # ĐÓNG GÓI VÀ KIỂM TRA SỨC MẠNH ÉP XUNG
    # ---------------------------------------
    # Lượng tử hoá làm mất khả năng Lưu dưới dạng state_dict() thuần, nên ta phải gói Trình Bọc bằng JIT Trace/Script
    # Lưu ý: PyTorch cần Input mẫu để dịch ra Script (Tracer)
    traced_int8 = torch.jit.trace(int8_model, torch.randn(1, 80, 100))
    traced_int8.save("quantized_int8_model.pt")
    
    torch.save(dummy_model.state_dict(), "original_fp32_model.pt")
    
    # Tính toán sụt giảm dung lượng Model
    fp32_size = os.path.getsize("original_fp32_model.pt") / 1e6
    int8_size = os.path.getsize("quantized_int8_model.pt") / 1e6
    
    print("\n[BÁO CÁO THU GỌN MODULE]")
    print(f"Kích thước Mô hình FP32 nguyên bản:  {fp32_size:.2f} MB")
    print(f"Kích thước Mô hình INT8 tĩnh:        {int8_size:.2f} MB")
    print(f"=> Thu gọn được:                     {fp32_size/int8_size:.1f} lần!")
