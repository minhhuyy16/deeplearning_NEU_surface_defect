import torch
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from data_loader import get_data_loaders
from models import CustomCNN, get_resnet_model, get_mobilenet_model

def plot_combined_history():
    """Đọc dữ liệu lịch sử huấn luyện của cả 3 mô hình và vẽ đồ thị đối chiếu tổng hợp"""
    models_histories = {
        'Custom_CNN': 'Custom_CNN_history.json',
        'ResNet18': 'ResNet18_Transfer_history.json',
        'MobileNetV2': 'MobileNetV2_Transfer_history.json'
    }
    
    # Kiểm tra xem có ít nhất một file lịch sử tồn tại không
    active_histories = {name: file for name, file in models_histories.items() if os.path.exists(file)}
    if not active_histories:
        print("[-] Không tìm thấy bất kỳ file lịch sử dạng .json nào để vẽ biểu đồ so sánh.")
        return

    # Khởi tạo khung hình gồm 2 phân vùng biểu đồ nằm ngang (1 hàng, 2 cột)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Sử dụng bảng màu chuyên nghiệp để phân biệt các mô hình
    colors = {'Custom_CNN': '#1f77b4', 'ResNet18': '#2ca02c', 'MobileNetV2': '#ff7f0e'}

    for name, file_path in active_histories.items():
        with open(file_path, 'r') as f:
            history = json.load(f)
        
        epochs = range(1, len(history['train_acc']) + 1)
        color = colors.get(name, '#7f7f7f')
        
        # 1. Vẽ đồ thị so sánh Accuracy (Bên trái)
        ax1.plot(epochs, history['val_acc'], label=f'{name} (Validation)', color=color, linewidth=2.5)
        ax1.plot(epochs, history['train_acc'], label=f'{name} (Train)', color=color, linestyle='--', alpha=0.5, linewidth=1.5)
        
        # 2. Vẽ đồ thị so sánh Hàm mất mát Loss (Bên phải)
        ax2.plot(epochs, history['val_loss'], label=f'{name} (Validation)', color=color, linewidth=2.5)
        ax2.plot(epochs, history['train_loss'], label=f'{name} (Train)', color=color, linestyle='--', alpha=0.5, linewidth=1.5)

    # Cấu hình giao diện đồ thị Accuracy
    ax1.set_title('ĐỒ THỊ SO SÁNH ĐỘ CHÍNH XÁC (ACCURACY)', fontsize=13, fontweight='bold', pad=15)
    ax1.set_xlabel('Epochs (Chu kỳ huấn luyện)', fontsize=11)
    ax1.set_ylabel('Accuracy (Mức độ chính xác)', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend(fontsize=10, loc='lower right')
    ax1.set_ylim([0, 1.05])

    # Cấu hình giao diện đồ thị Loss
    ax2.set_title('ĐỒ THỊ SO SÁNH HÀM MẤT MÁT (LOSS)', fontsize=13, fontweight='bold', pad=15)
    ax2.set_xlabel('Epochs (Chu kỳ huấn luyện)', fontsize=11)
    ax2.set_ylabel('Loss (Giá trị sai số)', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend(fontsize=10, loc='upper right')

    plt.tight_layout()
    plt.savefig('combined_history_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[+] Đã lưu biểu đồ so sánh liên hoàn (Acc & Loss) tại: combined_history_comparison.png")

def generate_combined_confusion_matrix(test_loader, class_names, num_classes):
    """Nạp trọng số và xếp 3 Ma trận nhầm lẫn của các mô hình nằm hàng ngang với nhau"""
    models_config = [
        {'name': 'Custom_CNN', 'file': 'best_Custom_CNN.pth', 'model': CustomCNN(num_classes=num_classes)},
        {'name': 'ResNet18_Transfer', 'file': 'best_ResNet18_Transfer.pth', 'model': get_resnet_model(num_classes=num_classes)},
        {'name': 'MobileNetV2_Transfer', 'file': 'best_MobileNetV2_Transfer.pth', 'model': get_mobilenet_model(num_classes=num_classes)}
    ]
    
    # Chỉ giữ lại các mô hình đã có file trọng số thực tế trong thư mục
    available_models = [m for m in models_config if os.path.exists(m['file'])]
    if not available_models:
        print("[-] Không tìm thấy file trọng số .pth nào để sinh Ma trận nhầm lẫn tổng hợp.")
        return
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Tạo luồng subplot động dựa trên số lượng mô hình thực tế tìm thấy
    fig, axes = plt.subplots(1, len(available_models), figsize=(7 * len(available_models), 6.5))
    
    # Đóng gói thành list nếu chỉ có duy nhất 1 mô hình khả dụng để tránh lỗi chỉ mục vòng lặp
    if len(available_models) == 1:
        axes = [axes]
        
    for i, config in enumerate(available_models):
        model = config['model']
        model.load_state_dict(torch.load(config['file'], map_location=device))
        model = model.to(device)
        model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        # Tính toán ma trận số liệu thực tế
        cm = confusion_matrix(all_labels, all_preds)
        
        # Biểu diễn trực quan bằng Heatmap dữ liệu
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=axes[i], cbar=False)
        axes[i].set_title(f"Confusion Matrix:\n{config['name']}", fontsize=12, fontweight='bold', pad=10)
        axes[i].set_xlabel('Nhãn Dự Đoán (Predicted)', fontsize=10)
        axes[i].set_ylabel('Nhãn Thực Tế (True)', fontsize=10)
        axes[i].set_xticklabels(class_names, rotation=45, ha='right')
        
    plt.tight_layout()
    plt.savefig('combined_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("[+] Đã trích xuất xong chuỗi Ma trận nhầm lẫn tổng hợp tại: combined_confusion_matrix.png")

if __name__ == '__main__':
    DATA_DIR = './dataset/NEU-DET'
    
    # Đọc luồng dữ liệu kiểm thử thực tế từ đĩa cứng
    try:
        _, test_loader, class_names = get_data_loaders(DATA_DIR, batch_size=32)
        num_classes = len(class_names)
    except Exception as e:
        # Cơ chế dự phòng trong trường hợp không tìm thấy dataset nhưng vẫn muốn xuất biểu đồ từ dữ liệu JSON có sẵn
        print(f"[*] Cảnh báo nạp Dataset: {e}. Hệ thống sẽ cố gộp đồ thị từ file lịch sử.")
        test_loader, class_names, num_classes = None, None, 6

    print("\n--- TIẾN TRÌNH 1: KHỞI CHẠY TRÍCH XUẤT ĐỒ THỊ BIẾN THIÊN TỔNG HỢP ---")
    plot_combined_history()
    
    if test_loader is not None and class_names is not None:
        print("\n--- TIẾN TRÌNH 2: KHỞI CHẠY TRÍCH XUẤT CHUỖI MA TRẬN NHẦM LẪN LIÊN HOÀN ---")
        generate_combined_confusion_matrix(test_loader, class_names, num_classes)
        
    print("\n[==>] QUÁ TRÌNH KHỞI TẠO BÁO CÁO HÌNH ẢNH SO SÁNH ĐÃ HOÀN TẤT!")