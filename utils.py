import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
rcParams['axes.unicode_minus'] = False


def calculate_mse(pred, target):
    """计算均方误差"""
    return torch.mean((pred - target) ** 2).item()


def calculate_nmse(pred, target):
    """计算归一化均方误差"""
    mse = torch.mean((pred - target) ** 2)
    norm = torch.mean(target ** 2)
    return (mse / (norm + 1e-8)).item()


def calculate_psnr(pred, target, max_val=1.0):
    """计算峰值信噪比"""
    mse = torch.mean((pred - target) ** 2).item()
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(max_val / np.sqrt(mse))
    return psnr


def visualize_results(pred, target, noisy, save_path=None, num_samples=4):
    """可视化结果"""
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_samples):
        # 只显示实部（或可以显示幅度）
        pred_mag = torch.sqrt(pred[i, 0]**2 + pred[i, 1]**2).detach().cpu().numpy()
        target_mag = torch.sqrt(target[i, 0]**2 + target[i, 1]**2).detach().cpu().numpy()
        noisy_mag = torch.sqrt(noisy[i, 0]**2 + noisy[i, 1]**2).detach().cpu().numpy()
        
        axes[i, 0].imshow(noisy_mag, cmap='hot')
        axes[i, 0].set_title(f'噪声输入 (样本 {i+1})')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(target_mag, cmap='hot')
        axes[i, 1].set_title(f'真实信道 (样本 {i+1})')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(pred_mag, cmap='hot')
        axes[i, 2].set_title(f'预测结果 (样本 {i+1})')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"结果已保存到: {save_path}")
    else:
        plt.show()
    
    plt.close()


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, filepath)
    print(f"检查点已保存到: {filepath}")


def load_checkpoint(filepath, model, optimizer=None):
    """加载检查点"""
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    loss = checkpoint['loss']
    print(f"检查点已加载: epoch={epoch}, loss={loss:.6f}")
    return epoch, loss

