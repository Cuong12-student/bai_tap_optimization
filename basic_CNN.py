import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
import time
import ssl

# ==========================================================
# 1. CẤU HÌNH HỆ THỐNG & NẠP DỮ LIỆU CÓ SẴN (2000 TRAIN / 500 TEST)
# ==========================================================
ssl._create_default_https_context = ssl._create_unverified_context

if torch.cuda.is_available():
    device = torch.device("cuda")
    torch.cuda.empty_cache()
else:
    device = torch.device("cpu")

print(f" Thiết bị đang sử dụng: {device}")
if torch.cuda.is_available():
    print(f" Tên GPU: {torch.cuda.get_device_name(0)}\n")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Tải bộ dữ liệu CIFAR-10
full_trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
full_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# Cắt subset rút gọn để tối ưu hóa thời gian bài tập nhỏ
train_subset = Subset(full_trainset, range(5000))
test_subset = Subset(full_testset, range(1000))

trainloader = torch.utils.data.DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(test_subset, batch_size=64, shuffle=False, num_workers=0)


# ==========================================================
# 2. ĐỊNH NGHĨA KIẾN TRÚC MÔ HÌNH CNN CƠ BẢN (BASELINE)
# Không BatchNorm, Không Dropout
# ==========================================================
class BasicCNN(nn.Module):
    def __init__(self):
        super(BasicCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512), nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 64 * 8 * 8)
        return self.classifier(x)


# ==========================================================
# 3. HÀM HUÂN LUYỆN CHUNG (TRAINING LOOP)
# ==========================================================
def train_and_evaluate(model, optimizer, criterion, epochs=15):
    best_val_acc = 0.0
    patience_counter = 0
    convergence_epoch = -1
    start_time = time.time()
    final_loss = 0.0

    for epoch in range(epochs):
        # Giai đoạn Train
        model.train()
        running_loss = 0.0
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        final_loss = running_loss / len(trainloader.dataset)

        # Giai đoạn Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in testloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = (correct / total) * 100
        print(f"  Epoch [{epoch+1:02d}/{epochs}] | Train Loss: {final_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Thuật toán tính toán điểm hội tụ (Bão hòa)
        if val_acc > best_val_acc + 0.5:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 3 and convergence_epoch == -1:
            convergence_epoch = (epoch + 1) - patience_counter
            print(f"  >>> [Log] Phát hiện điểm bão hòa/hội tụ tại Epoch: {convergence_epoch}")

    total_duration = time.time() - start_time
    if convergence_epoch == -1: convergence_epoch = epochs

    return final_loss, best_val_acc, total_duration, convergence_epoch


# ==========================================================
# 4. TIẾN HÀNH HUÂN LUYỆN BƯỚC 1
# ==========================================================
criterion = nn.CrossEntropyLoss()
num_epochs = 15

print(" Đang huấn luyện: CNN Cơ bản (SGD thuần)...")
model1 = BasicCNN().to(device)
optimizer1 = optim.SGD(model1.parameters(), lr=0.01)
loss1, acc1, time1, conv1 = train_and_evaluate(model1, optimizer1, criterion, num_epochs)
print("✔️ Hoàn thành Bước 1.\n")


# ==========================================================
# 5. KẾT XUẤT BẢNG KẾT QUẢ
# ==========================================================
print("\n" + "=" * 50)
print("   KẾT QUẢ GHI NHẬN HOÀN CHỈNH CHO BÁO CÁO BƯỚC 1")
print("=" * 50)
print(f"{'Tiêu chí yêu cầu':<30} | {'Kết quả đo được':<15}")
print("-" * 50)
print(f"{'1. Training Loss cuối cùng':<30} | {loss1:<15.4f}")
print(f"{'2. Validation Accuracy cao nhất':<30} | {acc1:<14.2f}%")
print(f"{'3. Thời gian train tổng cộng':<30} | {time1:<10.2f} giây")
print(f"{'4. Số epoch convergence':<30} | Epoch {conv1:<8}")
print("=" * 50)