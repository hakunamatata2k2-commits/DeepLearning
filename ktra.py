import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import os
import torch.nn.functional as F
import numpy as np

# ==========================================
# 1. CẤU HÌNH (SỬA ĐƯỜNG DẪN ẢNH TẠI ĐÂY)
# ==========================================
# Đường dẫn 
DUONG_DAN_ANH = r"C:\Users\ADMIN\Downloads\th.PNG"

# Tên file model đã train (phải khớp với file đã lưu)
FILE_MODEL = 'model_squeezenet_optimized.pth' 

# Thư mục dữ liệu để lấy danh sách tên nhân vật
DATA_DIR = 'Prj'  

# Thiết bị (ưu tiên GPU)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. HÀM LOAD MODEL
# ==========================================
def load_checkpoint(filepath, num_classes, device):
    print(f"-> Đang tải mô hình từ: {filepath}")
    
    # Khởi tạo kiến trúc SqueezeNet 1.1 y hệt lúc train
    model = models.squeezenet1_1(weights=None) 
    
    # Cấu hình lại Classifier cho khớp với code train
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Conv2d(512, num_classes, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1))
    )
    model.num_classes = num_classes
    
    # Load trọng số đã lưu
    try:
        model.load_state_dict(torch.load(filepath, map_location=device))
        print("-> Load trọng số thành công!")
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file '{filepath}'")
        return None
    except Exception as e:
        print(f"LỖI: Không load được model. Chi tiết: {e}")
        return None

    model = model.to(device)
    model.eval() # Chuyển sang chế độ dự đoán
    return model

# ==========================================
# 3. HÀM DỰ ĐOÁN (HIỂN THỊ TOP 3)
# ==========================================
def predict_image(image_path, model, class_names, device):
    # Chuẩn bị transform giống hệt val_transforms trong main.py
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Mở ảnh
    try:
        image = Image.open(image_path).convert('RGB')
    except:
        print(f"LỖI: Không mở được ảnh tại {image_path}")
        return

    # Chuyển ảnh thành Tensor
    image_tensor = transform(image).unsqueeze(0).to(device)

    # DỰ ĐOÁN VỚI TTA (Test Time Augmentation)
    with torch.no_grad():
        # 1. Dự đoán ảnh gốc
        output1 = model(image_tensor)
        output1 = output1.view(image_tensor.size(0), -1)
        
        # 2. Dự đoán ảnh lật ngang
        img_flipped = torch.flip(image_tensor, dims=[3])
        output2 = model(img_flipped)
        output2 = output2.view(image_tensor.size(0), -1)
        
        # 3. Lấy trung bình cộng
        avg_output = (output1 + output2) / 2
        
        # Tính xác suất
        probabilities = F.softmax(avg_output, dim=1)
        
        # --- SỬA ĐỔI: LẤY TOP 3 THAY VÌ CHỈ MAX ---
        # Lấy 3 giá trị cao nhất và chỉ số của chúng
        topK_probs, topK_indices = torch.topk(probabilities, 3)

    # Chuyển về dạng list để dễ xử lý
    topK_probs = topK_probs.cpu().numpy()[0]
    topK_indices = topK_indices.cpu().numpy()[0]

    print("\n" + "="*30)
    print(f"   KẾT QUẢ DỰ ĐOÁN (TOP 3)")
    print("="*30)
    
    # In ra màn hình console
    result_text = ""
    for i in range(3):
        idx = topK_indices[i]
        name = class_names[idx]
        score = topK_probs[i] * 100
        print(f"{i+1}. {name:<20}: {score:.2f}%")
        
        # Tạo chuỗi text để hiển thị lên ảnh
        result_text += f"{name}: {score:.1f}%\n"

    print("="*30)

    # Hiển thị ảnh kèm kết quả Top 3
    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    
    # Hiển thị text lên góc trên của ảnh
    # bbox là tạo khung nền trắng cho chữ dễ đọc
    plt.text(10, 30, result_text.strip(), color='red', fontsize=12, weight='bold',
             bbox=dict(facecolor='white', alpha=0.7))
    
    plt.title(f"Dự đoán: {class_names[topK_indices[0]]}", fontsize=14, color='blue')
    plt.axis('off')
    plt.show()

# ==========================================
# 4. CHẠY CHƯƠNG TRÌNH
# ==========================================
if __name__ == '__main__':
    # Bước 1: Lấy danh sách tên nhân vật tự động từ thư mục Prj
    if os.path.exists(DATA_DIR):
        class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
        print(f"Danh sách nhân vật ({len(class_names)}): {class_names}")
    else:
        print(f"LỖI: Không tìm thấy thư mục dữ liệu '{DATA_DIR}' để lấy tên nhân vật.")
        exit()

    # Bước 2: Load model
    model = load_checkpoint(FILE_MODEL, len(class_names), device)

    # Bước 3: Dự đoán
    if model:
        predict_image(DUONG_DAN_ANH, model, class_names, device)