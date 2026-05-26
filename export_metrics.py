import torch
import os
import numpy as np
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

# Import từ các file có sẵn của bạn
from data_loader import get_data_loaders
from models import CustomCNN, get_resnet_model, get_mobilenet_model

def calculate_metrics(model, dataloader, device, num_classes):
    """Hàm chạy suy luận và tính toán toàn bộ chỉ số cho một mô hình"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Tính các chỉ số Macro
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # Tính AUC (Cần try-except để tránh lỗi nếu tập test quá nhỏ bị thiếu class)
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except ValueError:
        auc = 0.0

    # Tính Ma trận nhầm lẫn
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))

    return acc, prec, rec, f1, auc, cm

def main():
    DATA_DIR = './dataset/NEU-DET'
    
    # Nạp dữ liệu đánh giá (Sử dụng tập Validation hiện có để có số lượng mẫu lớn, chính xác)
    print("[*] Đang nạp dữ liệu đánh giá...")
    _, test_loader, class_names = get_data_loaders(DATA_DIR, batch_size=32)
    num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Cấu hình danh sách 3 mô hình
    models_config = [
        {'name': 'Custom_CNN', 'file': 'best_Custom_CNN.pth', 'model': CustomCNN(num_classes=num_classes)},
        {'name': 'ResNet18_Transfer', 'file': 'best_ResNet18_Transfer.pth', 'model': get_resnet_model(num_classes=num_classes)},
        {'name': 'MobileNetV2_Transfer', 'file': 'best_MobileNetV2_Transfer.pth', 'model': get_mobilenet_model(num_classes=num_classes)}
    ]

    output_file = 'test_metrics_summary.txt'

    with open(output_file, 'w', encoding='utf-8') as f:
        for config in models_config:
            if not os.path.exists(config['file']):
                print(f"[-] Bỏ qua {config['name']} vì không thấy file trọng số.")
                continue

            print(f"[+] Đang chạy kiểm thử và tính toán chỉ số cho: {config['name']}...")
            model = config['model']
            model.load_state_dict(torch.load(config['file'], map_location=device))
            model = model.to(device)

            # Lấy kết quả
            acc, prec, rec, f1, auc, cm = calculate_metrics(model, test_loader, device, num_classes)

            # --- GHI VÀO FILE THEO ĐÚNG FORMAT BẠN YÊU CẦU ---
            f.write(f"====== TEST METRICS SUMMARY: {config['name'].upper()} ======\n")
            f.write(f"Accuracy: {acc:.6f}\n")
            f.write(f"Precision_macro: {prec:.6f}\n")
            f.write(f"Recall_macro: {rec:.6f}\n")
            f.write(f"F1_macro: {f1:.6f}\n")
            f.write(f"Macro_AUC: {auc:.6f}\n\n")

            f.write("Confusion Matrix:\n")
            # Chuyển numpy array thành chuỗi đẹp mắt, không có dấu phẩy
            f.write(np.array2string(cm, separator=' '))
            f.write("\n\n")

            f.write("TP / FP / TN / FN per class:\n")
            for i, cls_name in enumerate(class_names):
                TP = cm[i, i]
                FP = cm[:, i].sum() - TP
                FN = cm[i, :].sum() - TP
                TN = cm.sum() - (TP + FP + FN)
                f.write(f"{cls_name}: {{'TP': {TP}, 'FP': {FP}, 'TN': {TN}, 'FN': {FN}}}\n")

            f.write("\n" + "="*55 + "\n\n")

    print(f"\n[==>] HOÀN TẤT! Đã xuất toàn bộ báo cáo ra file: {output_file}")

if __name__ == '__main__':
    main()