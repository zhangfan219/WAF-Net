from datetime import datetime
import numpy as np
import torch
import pywt
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Dataset, DataLoader
import json
from torch.optim import Adam
from torchvision.ops import DeformConv2d
from tqdm import tqdm
import sys
args = {
    'BATCH_SIZE': 64,
    'LEARNING_RATE': 0.005,
    'NUM_EPOCH': 20,
    'dwt_component':'LL'
}
# DWT preprocessing function
def dwt_component(image, wavelet='db4', level=1, target_size=(26, 26), component='LL'):
    if image.is_cuda:
        image = image.cpu()
    image_np = image.numpy()
    coeffs = pywt.wavedec2(image_np.squeeze(), wavelet=wavelet, level=level)
    LL, (LH, HL, HH) = coeffs[0], coeffs[1]  # Extract LL and detail coefficients for level 1
    # Select the desired component
    if component == 'LL':
        selected = LL
    elif component == 'LH':
        selected = LH
    elif component == 'HL':
        selected = HL
    elif component == 'HH':
        selected = HH
    else:
        raise ValueError("Component must be one of 'LL', 'LH', 'HL', or 'HH'")

    selected_tensor = torch.from_numpy(selected).float()
    selected_tensor = selected_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, h, w]
    selected_tensor = F.interpolate(selected_tensor, size=target_size, mode='bilinear', align_corners=False)
    return selected_tensor.squeeze(0)  # [1, target_size]

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x).squeeze(-1).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1).squeeze(-1))
        out = avg_out + max_out
        return self.sigmoid(out).unsqueeze(-1).unsqueeze(-1)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class DCAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16, kernel_size=7):
        super(DCAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention(kernel_size)
        # 动态权重预测网络
        self.weight_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, 2, kernel_size=1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        # 预测通道和空间注意力的权重
        weights = self.weight_predictor(x).squeeze(-1).squeeze(-1)  # [batch, 2]
        channel_weight, spatial_weight = weights[:, 0], weights[:, 1]
        # 计算注意力
        channel_att = self.channel_attention(x)
        spatial_att = self.spatial_attention(x)

        x = x * channel_att * channel_weight.view(-1, 1, 1, 1)
        out = x * spatial_att * spatial_weight.view(-1, 1, 1, 1)
        return out

class ResDeformCE(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResDeformCE, self).__init__()
        # 偏移量卷积，用于学习可变形卷积的偏移量
        self.offset_conv = nn.Conv2d(in_channels, 2 * 3 * 3, kernel_size=3, padding=1)
        # 可变形卷积
        self.deform_conv = DeformConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        # 跳跃连接，用于残差学习
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        offset = self.offset_conv(x)
        out = self.deform_conv(x, offset)
        out = self.bn(out)
        out = self.relu(out + self.shortcut(x))
        return out

class GhostConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, ratio=2):
        super(GhostConv, self).__init__()
        intrinsic_channels = out_channels // ratio
        self.primary_conv = nn.Conv2d(in_channels, intrinsic_channels, kernel_size, stride, padding=kernel_size//2)
        self.cheap_operation = nn.Conv2d(intrinsic_channels, out_channels - intrinsic_channels, kernel_size=3, padding=1, groups=intrinsic_channels)

    def forward(self, x):
        intrinsic = self.primary_conv(x)
        ghost = self.cheap_operation(intrinsic)
        out = torch.cat([intrinsic, ghost], dim=1)
        return out

class SpatialEnhancedGhostConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(SpatialEnhancedGhostConv, self).__init__()
        self.ghost_conv = GhostConv(in_channels, out_channels)
        # 使用扩张卷积增强感受野
        # 锯齿状 HDC：扩张率 [1, 2, 3]
        self.spatial_enhance1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, dilation=1)
        self.spatial_enhance2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=2, dilation=2)
        self.spatial_enhance3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=3, dilation=3)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.ghost_conv(x)
        # 并行应用锯齿状 HDC
        out1 = self.spatial_enhance1(out)
        out2 = self.spatial_enhance2(out)
        out3 = self.spatial_enhance3(out)
        out = out1 + out2 + out3
        out = self.bn(out)
        out = self.relu(out)
        return out

class FeatureFusionWeightGenerator(nn.Module):
    def __init__(self, in_channels):
        super(FeatureFusionWeightGenerator, self).__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4),
            nn.ReLU(),
            nn.Linear(in_channels // 4, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x1, x2):
        u = x1 + x2
        s = self.global_pool(u).view(u.size(0), -1)
        weights = self.fc(s).view(u.size(0), u.size(1), 1, 1)
        return x1 * weights + x2 * (1 - weights)

class DualFusionModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DualFusionModule, self).__init__()
        self.branch1 = ResDeformCE(in_channels, out_channels)
        self.branch2 = SpatialEnhancedGhostConv(in_channels, out_channels)
        self.fusion = FeatureFusionWeightGenerator(out_channels)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        out = self.fusion(x1, x2)
        return out

class IRAM(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_factor=6):
        super(IRAM, self).__init__()
        mid_channels = in_channels * expansion_factor

        # Inverted residual block
        self.expand = nn.Conv2d(in_channels, mid_channels, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.depthwise = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, groups=mid_channels)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.project = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(out_channels)

        # Lightweight attention(SE)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // 8, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(out_channels // 8, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

        # Shortcut connection
        self.shortcut = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.expand(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.depthwise(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.project(out)
        out = self.bn3(out)

        # Apply attention
        attn = self.attention(out)
        out = out * attn

        out = out + identity
        out = self.relu(out)
        return out

class AFRM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(AFRM, self).__init__()
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
        self.refine_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        pooled = self.global_pool(x)
        # 转换为 2D 张量以适应 nn.Linear
        pooled = pooled.squeeze(-1).squeeze(-1)  # 形状: [batch_size, channels]
        gate = self.gate(pooled)
        # 恢复为 4D 张量以便广播
        gate = gate.unsqueeze(-1).unsqueeze(-1)  # 形状: [batch_size, channels, 1, 1]
        refined = self.refine_conv(x)
        out = x + gate * refined
        out = self.bn(out)
        out = self.relu(out)
        return out

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1, weights=None):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        self.weights = weights

    def forward(self, input, target):
        log_probs = F.log_softmax(input, dim=-1)
        n_classes = input.size(-1)
        smooth_target = torch.zeros_like(log_probs).fill_(self.smoothing / (n_classes - 1))
        smooth_target.scatter_(1, target.unsqueeze(1), 1 - self.smoothing)
        loss = -torch.mean(torch.sum(smooth_target * log_probs, dim=-1))
        if self.weights is not None:
            loss = loss * self.weights[target]
            loss = loss.mean()
        return loss

class My_Dataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.images = X.reshape(-1, 1, 52, 52)
        self.one_hot_labels = y
        self.transform = transform
        self.classes_dict = {
            "00000000": 0, "10000000": 1, "01000000": 2, "00100000": 3, "00010000": 4,
            "00001000": 5, "00000100": 6, "00000010": 7, "00000001": 8, "10100000": 9,
            "10010000": 10, "10001000": 11, "10000010": 12, "01100000": 13, "01010000": 14,
            "01001000": 15, "01000010": 16, "00101000": 17, "00100010": 18, "00011000": 19,
            "00010010": 20, "00001010": 21, "10101000": 22, "10100010": 23, "10011000": 24,
            "10010010": 25, "10001010": 26, "01101000": 27, "01100010": 28, "01011000": 29,
            "01010010": 30, "01001010": 31, "00101010": 32, "00011010": 33, "10101010": 34,
            "10011010": 35, "01101010": 36, "01011010": 37,
        }
        json_str = json.dumps(self.classes_dict, indent=4)
        with open("classes_dict.json", 'w') as json_file:
            json_file.write(json_str)
        self.classes_num_dict = {}
        self.image_labels = []
        self.images_num = []
        cnt = 0
        for one_hot_label in self.one_hot_labels:
            cnt += 1
            t = "".join(str(0) if ch is None else str(ch) for ch in one_hot_label)
            label = self.classes_dict[t]
            self.classes_num_dict[label] = self.classes_num_dict.get(label, 0) + 1
            self.image_labels.append(label)
        for i in sorted(self.classes_num_dict.keys()):
            self.images_num.append(self.classes_num_dict[i])
        self.num_classes = len(self.classes_num_dict)
        print("num_class:", self.num_classes)
        print("{}/{} images were found in the dataset.".format(cnt, sum(self.images_num)))

    def __len__(self):
        return sum(self.images_num)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.image_labels[idx]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image).float()
        if self.transform is not None:
            image = self.transform(image)
        return image, label

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.keep_prob1 = 0.6
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            DCAM(32),
            nn.MaxPool2d(kernel_size=2, stride=2))
        # 1x1 conv to adjust DWT channels
        self.dwt_adjust = nn.Conv2d(1, 32, kernel_size=1)

        self.layer2 = nn.Sequential(
            IRAM(32, 64),
            DCAM(64),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.layer3 = nn.Sequential(
            DualFusionModule(64, 128),  # Keep MERModule with AFRM
            AFRM(128),
            DCAM(128),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=1))

        self.fc1 = nn.Linear(7 * 7 * 128, 1250, bias=True)
        nn.init.xavier_uniform_(self.fc1.weight)
        self.layer4 = nn.Sequential(self.fc1, nn.ReLU())
        self.fc2 = nn.Linear(1250, 38, bias=True)
        nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, x):
        # # Compute DWT LL component for the input
        batch_size = x.size(0)
        dwt_out = torch.zeros(batch_size, 1, 26, 26)
        for i in range(batch_size):
            dwt_out[i] = dwt_component(x[i], level=1, target_size=(26, 26), component=args['dwt_component'])
        dwt_out = dwt_out.to(x.device)
        dwt_out = self.dwt_adjust(dwt_out)  # Adjust channels to match layer1 output

        # CNN path
        out = self.layer1(x)  # [batch_size, 32, 26, 26]
        out = out * dwt_out + out  # Skip connection: Add DWT LL component
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.view(out.size(0), -1)
        out = self.layer4(out)
        out = F.dropout(out, p=self.keep_prob1, training=self.training)#丢弃率60%
        out = self.fc2(out)
        return out

# Loss functions
def tv_loss(images):
    diff_x = images[:, :, 1:, :] - images[:, :, :-1, :]
    diff_y = images[:, :, :, 1:] - images[:, :, :, :-1]
    return torch.mean(torch.abs(diff_x)) + torch.mean(torch.abs(diff_y))

def sparse_loss(images):
    # 仅对缺陷像素（值为 2）计算 L1 范数
    defect_mask = (images == 2).float()
    return torch.mean(torch.abs(images * defect_mask))

def main():
    USE_CUDA = torch.cuda.is_available()
    DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
    mixed_data = np.load('MixedWM38.npz')
    print(mixed_data.files)
    train = mixed_data["arr_0"]
    label = mixed_data["arr_1"]
    X_train, X_test, y_train, y_test = train_test_split(train, label, test_size=0.2, random_state=42)
    print(y_train)
    train_dataset = My_Dataset(X_train, y_train)
    test_dataset = My_Dataset(X_test, y_test)
    print(X_train.shape)
    print(X_test.shape)
    train_loader = DataLoader(dataset=train_dataset, batch_size=args['BATCH_SIZE'], shuffle=True, num_workers=0,
                              drop_last=False)
    test_loader = DataLoader(dataset=test_dataset, batch_size=args['BATCH_SIZE'], shuffle=False, num_workers=0,
                             drop_last=False)
    print(len(train_loader))
    print(len(test_loader))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = CNN().to(DEVICE)

    class_weights = torch.ones(38, dtype=torch.float)
    for i in range(22, 38):
        class_weights[i] *= 1.5
    class_weights[6] = 2
    class_weights = class_weights / class_weights.sum() * 38
    class_weights = class_weights.to(device)

    loss_function = LabelSmoothingCrossEntropy(smoothing=0.1, weights=class_weights)
    optimizer = Adam(net.parameters(), lr=args['LEARNING_RATE'])

    best_acc = 0.0
    best_class_accuracies = None

    scheduler = StepLR(optimizer, step_size=3, gamma=0.5)
    train_losses = []
    val_losses = []
    lrs = []
    steps_per_epoch = 476
    total_steps = 0

    for epoch in range(args['NUM_EPOCH']):
        net.train()
        running_loss = 0.0
        correct = 0
        total = 0
        train_bar = tqdm(train_loader, file=sys.stdout, ncols=100)
        for images, labels in train_bar:
            images, labels = images.float().to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = loss_function(outputs, labels)
            loss = loss + 0.005 * tv_loss(images) + 0.005 * sparse_loss(images)  # Reduced weight
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            train_bar.set_description(
                f"Epoch [{epoch + 1}/{args['NUM_EPOCH']}] "
                f"Loss: {running_loss / (train_bar.n + 1):.3f} "
                f"Acc: {100. * correct / total:.2f}%"
            )
            train_losses.append(loss.item())
            lrs.append(optimizer.param_groups[0]['lr'])
            total_steps += 1

        net.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        current_labels = []
        current_predictions = []
        class_correct = torch.zeros(38, device=device)
        class_total = torch.zeros(38, device=device)

        with torch.no_grad():
            test_bar = tqdm(test_loader, file=sys.stdout, ncols=100)
            for images, labels in test_bar:
                images, labels = images.float().to(device), labels.to(device)
                outputs = net(images)
                val_loss += loss_function(outputs, labels).item()
                _, predicted = outputs.max(1)
                current_predictions.extend(predicted.cpu().numpy())
                current_labels.extend(labels.cpu().numpy())
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                test_bar.set_description(
                    f"Epoch [{epoch + 1}/{args['NUM_EPOCH']}] "

                )
                for label, prediction in zip(labels, predicted):
                    class_total[label] += 1
                    if label == prediction:
                        class_correct[label] += 1

        class_accuracies = {}
        for i in range(38):
            if class_total[i] > 0:
                class_accuracies[f"Class{i + 1}"] = (class_correct[i] / class_total[i] * 100).item()
            else:
                class_accuracies[f"Class{i + 1}"] = 0.0

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total
        val_loss /= len(test_loader)
        val_acc = 100. * val_correct / val_total
        val_losses.append(val_loss)

        print(f'Epoch {epoch + 1}/{args["NUM_EPOCH"]} | '
              f'Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | '
              f'Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | ')

        # 只在最佳准确率时保存混淆矩阵数据
        if val_acc > best_acc:
            best_acc = val_acc
            best_loss = val_loss
            best_class_accuracies = class_accuracies
            best_true_labels = current_labels
            best_predicted_labels = current_predictions

        scheduler.step()

    # 保存实验结果，只保存最佳结果的混淆矩阵数据
    try:
        with open("dwt.json", "r") as f:
            existing_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        existing_data = []
    experiment_data = {
        "model": "dwt_skip_cnn",
        "test_acc": best_acc,
        "test_loss": best_loss,
        "class_accuracies": best_class_accuracies,
        "hyperparams": args,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    existing_data.append(experiment_data)
    with open("dwt.json", "w") as f:
        json.dump(existing_data, f, indent=4)

    # 可视化 train_loss, val_loss 和 learning_rate 随 step 的变化（保持原样，省略代码）

# 可视化 train_loss, val_loss 和 learning_rate 随 step 的变化
    steps = np.arange(total_steps)  # 总步数 9520
    # 将 val_losses 扩展到每个 step（重复每个 epoch 的值）
    val_losses_expanded = np.repeat(val_losses, steps_per_epoch)

if __name__ == '__main__':
    main()