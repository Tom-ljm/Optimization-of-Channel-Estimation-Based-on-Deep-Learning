import torch
import torch.nn as nn
import os
import numpy as np
from tqdm import tqdm

from models.sta_resnet import create_sta_resnet
from data.data_generator import create_dataloaders
from utils import calculate_mse, calculate_nmse, calculate_psnr, visualize_results, load_checkpoint


def evaluate_model(model, test_loader, device, save_results=True, results_dir='results'):
    """评估模型"""
    model.eval()
    
    total_mse = 0.0
    total_nmse = 0.0
    total_psnr = 0.0
    num_batches = 0
    
    all_preds = []
    all_targets = []
    all_noisy = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='评估中'):
            noisy = batch['noisy'].to(device)
            clean = batch['clean'].to(device)
            
            pred = model(noisy)
            
            # 计算指标
            batch_mse = calculate_mse(pred, clean)
            batch_nmse = calculate_nmse(pred, clean)
            batch_psnr = calculate_psnr(pred, clean)
            
            total_mse += batch_mse
            total_nmse += batch_nmse
            total_psnr += batch_psnr
            num_batches += 1
            
            # 保存样本用于可视化
            if len(all_preds) < 8:  # 保存前8个样本
                all_preds.append(pred.cpu())
                all_targets.append(clean.cpu())
                all_noisy.append(noisy.cpu())
    
    # 平均指标
    avg_mse = total_mse / num_batches
    avg_nmse = total_nmse / num_batches
    avg_psnr = total_psnr / num_batches
    
    print("\n" + "="*50)
    print("评估结果:")
    print("="*50)
    print(f"平均MSE:  {avg_mse:.6f}")
    print(f"平均NMSE: {avg_nmse:.6f}")
    print(f"平均PSNR: {avg_psnr:.2f} dB")
    print("="*50)
    
    # 可视化结果
    if save_results and len(all_preds) > 0:
        os.makedirs(results_dir, exist_ok=True)
        
        # 合并所有样本
        pred_tensor = torch.cat(all_preds, dim=0)
        target_tensor = torch.cat(all_targets, dim=0)
        noisy_tensor = torch.cat(all_noisy, dim=0)
        
        # 可视化
        visualize_results(
            pred_tensor, 
            target_tensor, 
            noisy_tensor,
            save_path=os.path.join(results_dir, 'visualization.png'),
            num_samples=min(4, len(all_preds))
        )
        
        print(f"\n结果已保存到: {results_dir}/")
    
    return {
        'mse': avg_mse,
        'nmse': avg_nmse,
        'psnr': avg_psnr
    }


def evaluate_by_snr(model, test_loader, device):
    """按SNR分组评估"""
    model.eval()
    
    snr_groups = {}
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='按SNR评估中'):
            noisy = batch['noisy'].to(device)
            clean = batch['clean'].to(device)
            snr = batch['snr'].cpu().numpy()
            
            pred = model(noisy)
            
            # 按SNR分组
            for i in range(len(snr)):
                snr_val = int(snr[i])
                if snr_val not in snr_groups:
                    snr_groups[snr_val] = {'mse': [], 'nmse': [], 'psnr': []}
                
                pred_single = pred[i:i+1]
                clean_single = clean[i:i+1]
                
                snr_groups[snr_val]['mse'].append(calculate_mse(pred_single, clean_single))
                snr_groups[snr_val]['nmse'].append(calculate_nmse(pred_single, clean_single))
                snr_groups[snr_val]['psnr'].append(calculate_psnr(pred_single, clean_single))
    
    # 计算平均值
    print("\n" + "="*50)
    print("按SNR分组的评估结果:")
    print("="*50)
    print(f"{'SNR (dB)':<12} {'MSE':<15} {'NMSE':<15} {'PSNR (dB)':<15}")
    print("-"*50)
    
    for snr_val in sorted(snr_groups.keys()):
        mse_avg = np.mean(snr_groups[snr_val]['mse'])
        nmse_avg = np.mean(snr_groups[snr_val]['nmse'])
        psnr_avg = np.mean(snr_groups[snr_val]['psnr'])
        print(f"{snr_val:<12} {mse_avg:<15.6f} {nmse_avg:<15.6f} {psnr_avg:<15.2f}")
    
    print("="*50)


def main():
    # 配置参数（应与训练时保持一致）
    config = {
        'checkpoint_path': 'checkpoints/best_model_epoch_*.pth',  # 或指定具体路径
        'batch_size': 32,
        'num_test': 1000,
        'img_size': 64,
        'snr_range': (0, 30),
        'in_channels': 2,
        'num_res_blocks': 4,
        'base_channels': 64,
        'results_dir': 'results'
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 查找最新的检查点
    checkpoint_path = config['checkpoint_path']
    if '*' in checkpoint_path:
        import glob
        checkpoints = glob.glob(checkpoint_path)
        if checkpoints:
            checkpoint_path = max(checkpoints, key=os.path.getctime)
            print(f"找到检查点: {checkpoint_path}")
        else:
            print("错误: 未找到检查点文件")
            return
    
    if not os.path.exists(checkpoint_path):
        print(f"错误: 检查点文件不存在: {checkpoint_path}")
        return
    
    # 创建测试数据加载器
    print("创建测试数据加载器...")
    _, _, test_loader = create_dataloaders(
        batch_size=config['batch_size'],
        num_train=100,  # 不需要
        num_val=100,   # 不需要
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
    
    # 加载检查点
    print(f"加载检查点: {checkpoint_path}")
    load_checkpoint(checkpoint_path, model)
    
    # 评估
    print("\n开始评估...")
    results = evaluate_model(model, test_loader, device, 
                            save_results=True, 
                            results_dir=config['results_dir'])
    
    # 按SNR评估
    print("\n按SNR分组评估...")
    evaluate_by_snr(model, test_loader, device)
    
    # 保存结果到文件
    results_file = os.path.join(config['results_dir'], 'evaluation_results.txt')
    os.makedirs(config['results_dir'], exist_ok=True)
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("STA-ResNet模型评估结果\n")
        f.write("="*50 + "\n")
        f.write(f"平均MSE:  {results['mse']:.6f}\n")
        f.write(f"平均NMSE: {results['nmse']:.6f}\n")
        f.write(f"平均PSNR: {results['psnr']:.2f} dB\n")
        f.write("="*50 + "\n")
    
    print(f"\n评估结果已保存到: {results_file}")


if __name__ == "__main__":
    main()

