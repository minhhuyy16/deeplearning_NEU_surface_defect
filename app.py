import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import pandas as pd

# Import các cấu trúc mạng từ models.py
from models import CustomCNN, get_resnet_model, get_mobilenet_model

# Cấu hình trang
st.set_page_config(page_title="Hệ thống Kiểm định Thép", page_icon="🏭", layout="wide")

# Danh sách các nhãn lỗi
CLASS_NAMES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']
CLASS_NAMES_VI = ['Nứt rạn dăm (Crazing)', 'Tạp chất (Inclusion)', 'Vết loang lổ (Patches)', 
                  'Bề mặt rỗ (Pitted Surface)', 'Vảy cán (Rolled-in Scale)', 'Trầy xước (Scratches)']

@st.cache_resource
def load_model(model_choice):
    """Load mô hình và lưu vào cache để không phải load lại mỗi lần đổi ảnh"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(CLASS_NAMES)
    
    try:
        if model_choice == "Custom CNN (Tự xây dựng)":
            model = CustomCNN(num_classes=num_classes)
            model.load_state_dict(torch.load('best_Custom_CNN.pth', map_location=device))
        elif model_choice == "ResNet18 (Học chuyển giao)":
            model = get_resnet_model(num_classes=num_classes)
            model.load_state_dict(torch.load('best_ResNet18_Transfer.pth', map_location=device))
        elif model_choice == "MobileNetV2 (Học chuyển giao)":
            model = get_mobilenet_model(num_classes=num_classes)
            model.load_state_dict(torch.load('best_MobileNetV2_Transfer.pth', map_location=device))
            
        model = model.to(device)
        model.eval()
        return model, device
    except FileNotFoundError:
        st.error(f"❌ Không tìm thấy file trọng số cho {model_choice}. Vui lòng kiểm tra lại quá trình huấn luyện!")
        return None, None

def preprocess_image(image):
    """Tiền xử lý ảnh giống hệt như lúc Validation"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    # Thêm batch dimension (1, C, H, W)
    return transform(image).unsqueeze(0)

# --- GIAO DIỆN CHÍNH ---

st.title("🏭 Hệ Thống Phân Loại Lỗi Bề Mặt Thép")
st.markdown("Hỗ trợ nhận diện tự động 6 loại khuyết tật bề mặt thép bằng Deep Learning.")

# Sidebar - Cấu hình
with st.sidebar:
    st.header("⚙️ Cấu hình Model")
    model_choice = st.radio(
        "Chọn kiến trúc mạng nơ-ron:",
        ("Custom CNN (Tự xây dựng)", "ResNet18 (Học chuyển giao)", "MobileNetV2 (Học chuyển giao)")
    )
    
    st.info("💡 **Mẹo:** ResNet18 thường cho độ chính xác cao nhất, trong khi MobileNetV2 tối ưu cho tốc độ.")

# Load model dựa trên lựa chọn
model, device = load_model(model_choice)

# Vùng tải ảnh
uploaded_file = st.file_uploader("Tải ảnh bề mặt thép cần kiểm tra (.jpg, .png, .jpeg):", type=["jpg", "png", "jpeg"])

if uploaded_file is not None and model is not None:
    col1, col2 = st.columns(2)
    
    # Hiển thị ảnh đầu vào
    image = Image.open(uploaded_file).convert('RGB')
    with col1:
        st.image(image, caption="Ảnh đầu vào", use_container_width=True)
        
    # Nút bấm dự đoán
    with col2:
        st.subheader("Kết quả Phân tích")
        if st.button("🚀 Bắt đầu quét AI", use_container_width=True):
            with st.spinner('Đang nội suy mô hình...'):
                # Xử lý suy luận (Inference)
                input_tensor = preprocess_image(image).to(device)
                
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = F.softmax(outputs, dim=1)[0] * 100
                    
                # Lấy kết quả cao nhất
                max_prob, predicted_idx = torch.max(probabilities, 0)
                predicted_class_en = CLASS_NAMES[predicted_idx]
                predicted_class_vi = CLASS_NAMES_VI[predicted_idx]
                
                # Hiển thị kết quả chính
                st.success("Hoàn thành!")
                st.markdown("### Phân loại lỗi:")
                st.markdown(f"<h2 style='color: #FF4B4B;'>{predicted_class_vi}</h2>", unsafe_allow_html=True)
                st.metric(label="Độ tin cậy (Confidence)", value=f"{max_prob.item():.2f}%")
                
                # Hiển thị biểu đồ phân phối xác suất
                st.markdown("#### Phân phối xác suất:")
                prob_df = pd.DataFrame({
                    'Loại lỗi': CLASS_NAMES,
                    'Xác suất (%)': probabilities.cpu().numpy()
                })
                st.bar_chart(prob_df.set_index('Loại lỗi'))