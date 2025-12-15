import torch
import torch.nn as nn
import torch.optim
import torchvision
import torch.utils.data
import numpy as np
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os
from torchvision.utils import save_image

# --- 1. 配置与预处理 ---
def main():
    # 自动创建保存图片的文件夹
    os.makedirs('img', exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    batch_size = 128

    # 数据加载
    train_dataset = datasets.MNIST(root='data/', train=True, download=True, transform=transform)
    
    # 【注意】Windows下如果不加 if __name__ == '__main__'，num_workers只能设为0
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size,          
        shuffle=True,
        num_workers=2,           
        pin_memory=True          
    )

    # --- 2. 模型定义 ---
    class Discriminator(nn.Module):
        def __init__(self):
            super(Discriminator, self).__init__()
            self.main = nn.Sequential(
                nn.Linear(784, 256),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.3),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            x = x.view(-1, 784) 
            return self.main(x)

    class Generator(nn.Module):
        def __init__(self):
            super(Generator, self).__init__()
            self.main = nn.Sequential(
                nn.Linear(100, 256),
                nn.LeakyReLU(0.2),
                nn.Linear(256, 784),
                nn.Tanh()
            )

        def forward(self, x):
            img = self.main(x)
            img = img.view(-1, 1, 28, 28) 
            return img

    # --- 3. 初始化 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备: {device}")

    D = Discriminator().to(device)
    G = Generator().to(device)

    # 固定噪声，用于观察生成效果的进化（像一把固定的钥匙）
    fixed_z = torch.randn(64, 100).to(device)

    criterion = nn.BCELoss()
    lr = 0.0002
    optimizer_D = torch.optim.Adam(D.parameters(), lr=lr)
    optimizer_G = torch.optim.Adam(G.parameters(), lr=lr)

    loss_Des = []
    loss_Ges = []

    # --- 4. 训练循环 ---
    EPOCH = 20 # 建议跑 20-50 轮效果更好
    print("开始训练...")
    
    for epoch in range(EPOCH):
        for i, (images, _) in enumerate(train_dataloader):
            
            # --- 准备数据 ---
            real_images = images.to(device)
            current_batch_size = real_images.size(0) # 防止最后一次不足128
            
            real_labels = torch.ones(current_batch_size, 1).to(device)
            fake_labels = torch.zeros(current_batch_size, 1).to(device)

            # =======================
            #   训练 判别器 (D)
            # =======================
            optimizer_D.zero_grad()
            
            # 1. 真的图片
            output_real = D(real_images)
            loss_real = criterion(output_real, real_labels)
            
            # 2. 假的图片
            z = torch.randn(current_batch_size, 100).to(device)
            fake_images = G(z)
            
            # detach() 截断梯度，只训练D，不传给G
            output_fake = D(fake_images.detach()) 
            loss_fake = criterion(output_fake, fake_labels)
            
            loss_D = loss_real + loss_fake
            loss_D.backward()
            optimizer_D.step()

            # =======================
            #   训练 生成器 (G)
            # =======================
            optimizer_G.zero_grad()
            
            # G 希望 D 认为这些假图是真的 (标签设为1)
            output_fake_for_g = D(fake_images)
            loss_G = criterion(output_fake_for_g, real_labels)
            
            loss_G.backward()
            optimizer_G.step()
            
            # --- 记录与打印 ---
            if i % 100 == 0:
                print(f"Epoch [{epoch}/{EPOCH}] Step {i}: D_loss={loss_D.item():.4f}, G_loss={loss_G.item():.4f}")
                loss_Des.append(loss_D.item())
                loss_Ges.append(loss_G.item())
            
            # 每 400 步保存一次图片
            if i % 400 == 0:
                with torch.no_grad():
                    # 使用固定噪声生成，方便对比
                    fake_images_view = G(fixed_z)
                    fn = f'./img/epoch_{epoch}_step_{i}.png' 
                    save_image(fake_images_view, fn, normalize=True)

    print("训练结束！")

    # --- 5. 绘制 Loss 曲线 ---
    plt.figure(figsize=(10,5))
    plt.title("Generator and Discriminator Loss During Training")
    plt.plot(loss_Des, label="D Loss")
    plt.plot(loss_Ges, label="G Loss")
    plt.xlabel("iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()

# Windows下多进程保护
if __name__ == '__main__':
    main()