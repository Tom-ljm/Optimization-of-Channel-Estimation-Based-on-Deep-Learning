"""快速训练脚本 - 用于快速测试（少量epoch和样本）"""
import torch
import torch.nn as nn
import torch.optim as optim
import os

from models.sta_resnet import create_sta_resnet
from data.data_generator import create_dataloaders
from utils import calculate_mse, calculate_nmse, save_checkpoint


def main():
    # 快速测试配置（少量数据，少量epoch）
    config = {
        'batch_size': 8,
        'num_epochs': 5,  # 快速测试用5个epoch
        'learning_rate': 1e-3,
        'num_train': 200,  # 少量训练样本
        'num_val': 50,
        'num_test': 50,
        'img_size': 64,
        'snr_range': (0, 30),
        'in_channels': 2,
        'num_res_blocks': 4,
        'base_channels': 64,
        'checkpoint_dir': 'checkpoints',
    }
    
    # 创建目录
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据加载器
    print("创建数据加载器...")
    train_loader, val_loader, _ = create_dataloaders(
        batch_size=config['batch_size'],
        num_train=config['num_train'],
        num_val=config['num_val'],
        num_test=config['num_test'],
        img_size=config['img_size'],
        snr_range=config['snr_range']
    )
    
    # 创建模型
    print("创建模型...")
    model = create_sta_resnet(
        in_channels=config['in_channels'],
        num_res_blocks=config['num_res_blocks'],
        base_channels=config['base_channels']
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"总参数量: {total_params:,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    
    # 训练循环
    print("开始训练...")
    best_val_loss = float('inf')
    
    for epoch in range(config['num_epochs']):
        # 训练
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            noisy = batch['noisy'].to(device)
            clean = batch['clean'].to(device)
            
            optimizer.zero_grad()
            pred = model(noisy)
            loss = criterion(pred, clean)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                noisy = batch['noisy'].to(device)
                clean = batch['clean'].to(device)
                pred = model(noisy)
                loss = criterion(pred, clean)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}/{config['num_epochs']} - "
              f"训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            checkpoint_path = os.path.join(config['checkpoint_dir'], 'quick_test_model.pth')
            save_checkpoint(model, optimizer, epoch, avg_val_loss, checkpoint_path)
            print(f"  ✓ 保存最佳模型")
    
    print(f"\n快速训练完成！最佳验证损失: {best_val_loss:.6f}")
    print(f"模型已保存到: {os.path.join(config['checkpoint_dir'], 'quick_test_model.pth')}")


if __name__ == "__main__":
    main()

