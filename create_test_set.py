import os
import random
import shutil
from PIL import Image, ImageFilter, ImageEnhance

def generate_test_set(data_dir, samples_per_class=5):
    """
    Trích xuất ngẫu nhiên ảnh từ train/val, biến tấu và tạo thành tập test.
    """
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    test_dir = os.path.join(data_dir, 'test')
    
    # Tạo thư mục test nếu chưa có
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
        print(f"[*] Đã tạo thư mục gốc: {test_dir}")
        
    class_names = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    
    for cls in class_names:
        # Tạo thư mục con cho từng class trong test
        class_test_dir = os.path.join(test_dir, cls)
        if not os.path.exists(class_test_dir):
            os.makedirs(class_test_dir)
            
        # Gom chung ảnh từ cả train và val của class đó
        src_train_dir = os.path.join(train_dir, cls)
        src_val_dir = os.path.join(val_dir, cls)
        
        all_images = []
        if os.path.exists(src_train_dir):
            all_images.extend([os.path.join(src_train_dir, f) for f in os.listdir(src_train_dir) if f.endswith(('.jpg', '.png'))])
        if os.path.exists(src_val_dir):
            all_images.extend([os.path.join(src_val_dir, f) for f in os.listdir(src_val_dir) if f.endswith(('.jpg', '.png'))])
            
        if not all_images:
            print(f"[-] Bỏ qua {cls} vì không tìm thấy ảnh nguồn.")
            continue
            
        # Chọn ngẫu nhiên 5 ảnh
        selected_images = random.sample(all_images, min(samples_per_class, len(all_images)))
        
        print(f"[+] Đang sinh tập test cho lớp: {cls} ({len(selected_images)} ảnh)")
        
        for i, img_path in enumerate(selected_images):
            try:
                img = Image.open(img_path).convert('RGB')
                
                # --- CÁC PHÉP BIẾN TẤU (AUGMENTATION) ---
                # 1. Lật ảnh ngẫu nhiên
                if random.random() > 0.5:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                if random.random() > 0.5:
                    img = img.transpose(Image.FLIP_TOP_BOTTOM)
                    
                # 2. Xoay ảnh ngẫu nhiên (từ -30 đến 30 độ)
                angle = random.uniform(-30, 30)
                img = img.rotate(angle, resample=Image.BILINEAR, expand=False)
                
                # 3. Thay đổi độ sáng ngẫu nhiên
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(random.uniform(0.7, 1.3))
                
                # 4. Thêm Blur nhẹ ngẫu nhiên để giả lập sương mù nhà máy
                if random.random() > 0.5:
                    img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
                
                # --- LƯU ẢNH MỚI ---
                new_filename = f"test_{cls}_aug_{i+1}.jpg"
                dest_path = os.path.join(class_test_dir, new_filename)
                img.save(dest_path)
                
            except Exception as e:
                print(f"Lỗi khi xử lý ảnh {img_path}: {e}")

if __name__ == '__main__':
    # Trỏ đến đúng thư mục chứa dataset của bạn
    DATA_DIR = './dataset/NEU-DET' 
    generate_test_set(DATA_DIR, samples_per_class=5)
    print("\n[==>] HOÀN TẤT TẠO TẬP DỮ LIỆU TEST!")