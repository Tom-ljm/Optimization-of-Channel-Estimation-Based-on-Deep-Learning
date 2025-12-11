import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import time
from tqdm import tqdm

from models.sta_resnet import create_sta_resnet
from data.data_generator import create_dataloaders
from utils import calculate_mse, calculate_nmse, save_checkpoint


def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    total_nmse = 0.0
    num_batches = 0
    
    pbar = tqdm(train_loader, desc='训练中')
    for batch in pbar:
        noisy = batch['noisy'].to(device)
        clean = batch['clean'].to(device)
        
        # 前向传播
        optimizer.zero_grad()
        pred = model(noisy)
        
        # 计算损失
        loss = criterion(pred, clean)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        total_loss += loss.item()
        total_mse += calculate_mse(pred, clean)
        total_nmse += calculate_nmse(pred, clean)
        num_batches += 1
        
        # 更新进度条
        pbar.set_postfix({
            'Loss': f'{loss.item():.6f}',
            'MSE': f'{calculate_mse(pred, clean):.6f}',
            'NMSE': f'{calculate_nmse(pred, clean):.6f}'
        })
    
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_nmse = total_nmse / num_batches
    
    return avg_loss, avg_mse, avg_nmse


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_nmse = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='验证中'):
            noisy = batch['noisy'].to(device)
            clean = batch['clean'].to(device)
            
            pred = model(noisy)
            loss = criterion(pred, clean)
            
            total_loss += loss.item()
            total_mse += calculate_mse(pred, clean)
            total_nmse += calculate_nmse(pred, clean)
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    avg_mse = total_mse / num_batches
    avg_nmse = total_nmse / num_batches
    
    return avg_loss, avg_mse, avg_nmse


def main():
    # 配置参数
    config = {
        'batch_size': 32,
        'num_epochs': 50,
        'learning_rate': 1e-3,
        'weight_decay': 1e-5,
        'num_train': 8000,
        'num_val': 1000,
        'num_test': 1000,
        'img_size': 64,
        'snr_range': (0, 30),
        'in_channels': 2,
        'num_res_blocks': 4,
        'base_channels': 64,
        'checkpoint_dir': 'checkpoints',
        'log_dir': 'logs',
        'resume': None  # 如果要继续训练，设置检查点路径
    }
    
    # 创建目录
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建数据加载器
    print("创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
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
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # 恢复训练
    start_epoch = 0
    best_val_loss = float('inf')
    if config['resume'] and os.path.exists(config['resume']):
        checkpoint = torch.load(config['resume'])
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['loss']
        print(f"从epoch {start_epoch}恢复训练")
    
    # TensorBoard
    writer = SummaryWriter(log_dir=config['log_dir'])
    
    # 训练循环
    print("开始训练...")
    for epoch in range(start_epoch, config['num_epochs']):
        print(f"\nEpoch {epoch+1}/{config['num_epochs']}")
        print("-" * 50)
        
        # 训练
        train_loss, train_mse, train_nmse = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 验证
        val_loss, val_mse, val_nmse = validate(
            model, val_loader, criterion, device
        )
        
        # 学习率调度
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录到TensorBoard
        writer.add_scalar('Loss/Train', train_loss, epoch)
        writer.add_scalar('Loss/Val', val_loss, epoch)
        writer.add_scalar('MSE/Train', train_mse, epoch)
        writer.add_scalar('MSE/Val', val_mse, epoch)
        writer.add_scalar('NMSE/Train', train_nmse, epoch)
        writer.add_scalar('NMSE/Val', val_nmse, epoch)
        writer.add_scalar('LearningRate', current_lr, epoch)
        
        # 打印结果
        print(f"训练 - Loss: {train_loss:.6f}, MSE: {train_mse:.6f}, NMSE: {train_nmse:.6f}")
        print(f"验证 - Loss: {val_loss:.6f}, MSE: {val_mse:.6f}, NMSE: {val_nmse:.6f}")
        print(f"学习率: {current_lr:.2e}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(
                config['checkpoint_dir'], 
                f'best_model_epoch_{epoch+1}.pth'
            )
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
            print(f"✓ 保存最佳模型 (验证损失: {val_loss:.6f})")
        
        # 定期保存检查点
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(
                config['checkpoint_dir'], 
                f'checkpoint_epoch_{epoch+1}.pth'
            )
            save_checkpoint(model, optimizer, epoch, val_loss, checkpoint_path)
    
    writer.close()
    print("\n训练完成！")
    print(f"最佳验证损失: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()

