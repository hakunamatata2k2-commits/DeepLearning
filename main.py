import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. CẤU HÌNH
# ==========================================
DATA_DIR = 'Prj'
BATCH_SIZE = 16
NUM_EPOCHS = 40
TEST_SIZE = 0.3
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Device: {DEVICE}")

# ==========================================
# 2. CHUẨN BỊ DỮ LIỆU
# ==========================================
def prepare_data():
    if not os.path.exists(DATA_DIR):
        print(f"LỖI: Không tìm thấy thư mục '{DATA_DIR}'")
        return None, None, None

    train_transforms = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((227, 227)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        full_dataset = datasets.ImageFolder(DATA_DIR)
    except:
        return None, None, None

    targets = full_dataset.targets
    class_names = full_dataset.classes
    
    try:
        train_idx, val_idx = train_test_split(
            np.arange(len(targets)),
            test_size=TEST_SIZE,
            shuffle=True,
            stratify=targets,
            random_state=42
        )
    except ValueError:
        print("Lỗi: Dữ liệu quá ít để chia đều. Hãy thêm ảnh!")
        return None, None, None

    train_dataset = datasets.ImageFolder(DATA_DIR, transform=train_transforms)
    val_dataset = datasets.ImageFolder(DATA_DIR, transform=val_transforms)

    dataloaders = {
        'train': DataLoader(Subset(train_dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True),
        'val': DataLoader(Subset(val_dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False)
    }
    
    return dataloaders, {'train': len(train_idx), 'val': len(val_idx)}, class_names

# ==========================================
# 3. MÔ HÌNH (SMART UNFREEZE)
# ==========================================
def initialize_model(num_classes):
    print("Khoi tao SqueezeNet 1.1 (Smart Fine-tuning)...")
    try:
        weights = models.SqueezeNet1_1_Weights.DEFAULT
        model = models.squeezenet1_1(weights=weights)
    except:
        model = models.squeezenet1_1(pretrained=True)

    for i, (name, child) in enumerate(model.features.named_children()):
        if i < 8: 
            for param in child.parameters():
                param.requires_grad = False
        else:
            for param in child.parameters():
                param.requires_grad = True
            print(f"-> Unfrozen layer: features.{name}")

    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Conv2d(512, num_classes, kernel_size=1),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d((1, 1))
    )
    
    model.num_classes = num_classes
    return model.to(DEVICE)

# ==========================================
# 4. TTA LOGIC
# ==========================================
def predict_with_tta(model, inputs):
    out1 = model(inputs)
    out1 = out1.view(inputs.size(0), -1)
    
    inputs_flipped = torch.flip(inputs, dims=[3]) 
    out2 = model(inputs_flipped)
    out2 = out2.view(inputs.size(0), -1)
    
    return (out1 + out2) / 2

# ==========================================
# 5. TRAINING LOOP
# ==========================================
def train_model(model, dataloaders, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}', end=' ')
        
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    if phase == 'val':
                        outputs = predict_with_tta(model, inputs)
                    else:
                        outputs = model(inputs)
                        outputs = outputs.view(inputs.size(0), -1)
                    
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            if phase == 'train':
                scheduler.step()

            dataset_len = len(dataloaders[phase].dataset)
            epoch_loss = running_loss / dataset_len
            epoch_acc = running_corrects.double() / dataset_len

            print(f'| {phase} Acc: {epoch_acc:.4f}', end=' ')
            
            if phase == 'val':
                history['val_acc'].append(epoch_acc.item())
                history['val_loss'].append(epoch_loss)
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
            else:
                history['train_acc'].append(epoch_acc.item())
                history['train_loss'].append(epoch_loss)

        print()

    print(f'Best Val Acc (w/ TTA): {best_acc:.4f}')
    model.load_state_dict(best_model_wts)
    return model, history

# ==========================================
# 6. MAIN & VẼ BIỂU ĐỒ 
# ==========================================
if __name__ == '__main__':
    dataloaders, sizes, class_names = prepare_data()
    
    if dataloaders:
        model_ft = initialize_model(len(class_names))
        
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

        params_features = [p for n, p in model_ft.features.named_parameters() if p.requires_grad]
        params_classifier = [p for n, p in model_ft.classifier.named_parameters() if p.requires_grad]

        optimizer_ft = optim.SGD([
            {'params': params_features, 'lr': 1e-4},
            {'params': params_classifier, 'lr': 1e-3}
        ], momentum=0.9, weight_decay=1e-4)

        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=NUM_EPOCHS)

        model, hist = train_model(
            model_ft, dataloaders, criterion, optimizer_ft, scheduler, NUM_EPOCHS
        )

        torch.save(model.state_dict(), 'model_squeezenet_optimized.pth')
        print("Da luu model: model_squeezenet_optimized.pth")
        try:
            plt.figure(figsize=(14, 6)) 

            # Biểu đồ 1: Accuracy
            plt.subplot(1, 2, 1) 
            plt.plot(hist['train_acc'], label='Train Accuracy')
            plt.plot(hist['val_acc'], label='Validation Accuracy')
            plt.title('Biểu đồ Độ chính xác (Accuracy)')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True)

            # Biểu đồ 2: Loss (Hàm mất mát)
            plt.subplot(1, 2, 2) 
            plt.plot(hist['train_loss'], label='Train Loss', color='red')
            plt.plot(hist['val_loss'], label='Validation Loss', color='orange')
            plt.title('Biểu đồ Sai số (Loss)')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.grid(True)

            plt.tight_layout() 
            plt.show()
        except Exception as e:
            print(f"Lỗi vẽ biểu đồ: {e}")