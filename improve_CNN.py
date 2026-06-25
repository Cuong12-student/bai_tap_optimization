import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import transforms
from torch.utils.data import Subset
import time
import ssl

# ==========================================================
# 1. CẤU HÌNH HỆ THỐNG & NẠP DỮ LIỆU ĐỒNG BỘ (2000 TRAIN / 500 TEST)
# ==========================================================
ssl._create_default_https_context = ssl._create_unverified_context
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f" Thiết bị đang sử dụng cho Improve: {device}")
if torch.cuda.is_available():
    print(f" Tên GPU: {torch.cuda.get_device_name(0)}\n")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

full_trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
full_testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

# ĐÃ ĐỒNG BỘ: Chuyển về 5000 và 1000 ảnh để so sánh công bằng với file basic_CNN
train_subset = Subset(full_trainset, range(5000))
test_subset = Subset(full_testset, range(1000))


trainloader = torch.utils.data.DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=0)
testloader = torch.utils.data.DataLoader(test_subset, batch_size=64, shuffle=False, num_workers=0)


# ==========================================================
# 2. KIẾN TRÚC CNN CẢI TIẾN
# ==========================================================
class ImprovedCNN(nn.Module):
    def __init__(self, p_conv, p_fc):
        super(ImprovedCNN, self).__init__()
        self.features = nn.Sequential(
            # Khối 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(p_conv),

            # Khối 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(p_conv)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 8 * 8, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p_fc),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(-1, 64 * 8 * 8)
        return self.classifier(x)


# ==========================================================
# 3. HÀM HUÂN LUYỆN CHUNG
# ==========================================================
def train_and_evaluate(model, optimizer, criterion, epochs=15):
    best_val_acc = 0.0
    patience_counter = 0
    convergence_epoch = -1
    start_time = time.time()
    final_loss = 0.0

    for epoch in range(epochs):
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

        if val_acc > best_val_acc + 0.5:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 3 and convergence_epoch == -1:
            convergence_epoch = (epoch + 1) - patience_counter
            print(f"  >>> [Log] Phát hiện điểm bão hòa tại Epoch: {convergence_epoch}")

    total_duration = time.time() - start_time
    if convergence_epoch == -1: convergence_epoch = epochs

    return final_loss, best_val_acc, total_duration, convergence_epoch


# ==========================================================
# 4. TIẾN HÀNH HUÂN LUYỆN ĐỦ 4 CẤU HÌNH
# ==========================================================
criterion = nn.CrossEntropyLoss()
num_epochs = 15

# --- Cấu hình 1: ADAM + Mức Dropout Tiêu chuẩn (0.25 / 0.5) ---
print(" 1/4 Đang chạy: ADAM + Mức Dropout Tiêu chuẩn...")
m1 = ImprovedCNN(p_conv=0.25, p_fc=0.5).to(device)
opt1 = optim.Adam(m1.parameters(), lr=0.001)
loss1, acc1, time1, conv1 = train_and_evaluate(m1, opt1, criterion, num_epochs)

# --- Cấu hình 2: ADAM + Mức Dropout Thấp (0.1 / 0.2) ---
print("\n 2/4 Đang chạy: ADAM + Mức Dropout Thấp...")
m2 = ImprovedCNN(p_conv=0.1, p_fc=0.2).to(device)
opt2 = optim.Adam(m2.parameters(), lr=0.001)
loss2, acc2, time2, conv2 = train_and_evaluate(m2, opt2, criterion, num_epochs)

# --- Cấu hình 3: SGD + MOMENTUM + Mức Dropout Tiêu chuẩn (0.25 / 0.5) ---
print("\n 3/4 Đang chạy: SGD + MOMENTUM + Mức Dropout Tiêu chuẩn...")
m3 = ImprovedCNN(p_conv=0.25, p_fc=0.5).to(device)
opt3 = optim.SGD(m3.parameters(), lr=0.01, momentum=0.9)
loss3, acc3, time3, conv3 = train_and_evaluate(m3, opt3, criterion, num_epochs)

# --- Cấu hình 4: SGD + MOMENTUM + Mức Dropout Thấp (0.1 / 0.2) ---
print("\n 4/4 Đang chạy: SGD + MOMENTUM + Mức Dropout Thấp...")
m4 = ImprovedCNN(p_conv=0.1, p_fc=0.2).to(device)
opt4 = optim.SGD(m4.parameters(), lr=0.01, momentum=0.9)
loss4, acc4, time4, conv4 = train_and_evaluate(m4, opt4, criterion, num_epochs)

print("\n✔️ Hoàn thành toàn bộ thực nghiệm Bước 2.")


# ==========================================================
# 5. KẾT XUẤT BẢNG SO SÁNH 4 CỘT CHUẨN
# ==========================================================
print("\n" + "=" * 95)
print("              BẢNG TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ĐIỀU CHỈNH THAM SỐ ")
print("=" * 95)
print(f"{'Tiêu chí so sánh':<25} | {'CH1: Adam+DropChuẩn':<18} | {'CH2: Adam+DropThấp':<18} | {'CH3: SGD+Mom+DropCh':<18} | {'CH4: SGD+Mom+DropTh':<18}")
print("-"*95)
print(f"{'Training Loss cuối':<25} | {loss1:<18.4f} | {loss2:<18.4f} | {loss3:<18.4f} | {loss4:<18.4f}")
print(f"{'Validation Accuracy':<25} | {acc1:<17.2f}% | {acc2:<17.2f}% | {acc3:<17.2f}% | {acc4:<17.2f}%")
print(f"{'Thời gian huấn luyện':<25} | {time1:<13.2f} giây | {time2:<13.2f} giây | {time3:<13.2f} giây | {time4:<13.2f} giây")
print(f"{'Epoch Hội tụ (Ước tính)':<25} | Epoch {conv1:<12} | Epoch {conv2:<12} | Epoch {conv3:<12} | Epoch {conv4:<12}")
print("=" * 95)