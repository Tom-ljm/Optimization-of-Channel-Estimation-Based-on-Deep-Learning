import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio


class ChannelDataset(Dataset):
    """信道估计数据集"""
    def __init__(self, data_type='synthetic', data_path=None, num_samples=10000, 
                 img_size=64, snr_range=(0, 30), is_training=True):
        """
        初始化数据集
        
        Args:
            data_type: 'synthetic' 或 'real'
            data_path: 真实数据路径（如果使用真实数据）
            num_samples: 合成数据样本数量
            img_size: 图像尺寸（假设为方形）
            snr_range: SNR范围（dB）
            is_training: 是否为训练集
        """
        self.data_type = data_type
        self.img_size = img_size
        self.snr_range = snr_range
        self.is_training = is_training
        
        if data_type == 'synthetic':
            self.data = self._generate_synthetic_data(num_samples)
        else:
            self.data = self._load_real_data(data_path)
    
    def _generate_synthetic_data(self, num_samples):
        """生成合成MIMO信道数据"""
        data = []
        
        for _ in range(num_samples):
            # 生成真实的信道响应（复数）
            # 实部和虚部分别作为两个通道
            H_real = np.random.randn(self.img_size, self.img_size) * 0.5
            H_imag = np.random.randn(self.img_size, self.img_size) * 0.5
            
            # 添加多径效应（模拟）
            kernel_size = 5
            kernel = np.ones((kernel_size, kernel_size)) / (kernel_size ** 2)
            from scipy import ndimage
            H_real = ndimage.convolve(H_real, kernel, mode='constant')
            H_imag = ndimage.convolve(H_imag, kernel, mode='constant')
            
            # 归一化
            H_real = H_real / (np.std(H_real) + 1e-8)
            H_imag = H_imag / (np.std(H_imag) + 1e-8)
            
            # 堆叠为2通道
            H_clean = np.stack([H_real, H_imag], axis=0)
            
            # 添加噪声（模拟接收信号）
            snr_db = np.random.uniform(*self.snr_range)
            snr_linear = 10 ** (snr_db / 10)
            noise_power = 1.0 / snr_linear
            noise = np.random.randn(2, self.img_size, self.img_size) * np.sqrt(noise_power)
            H_noisy = H_clean + noise
            
            data.append({
                'noisy': H_noisy.astype(np.float32),
                'clean': H_clean.astype(np.float32),
                'snr': snr_db
            })
        
        return data
    
    def _load_real_data(self, data_path):
        """加载真实数据"""
        # 这里可以加载真实的数据文件
        # 暂时返回空列表，需要根据实际数据格式实现
        raise NotImplementedError("真实数据加载功能待实现")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]
        noisy = torch.from_numpy(sample['noisy'])
        clean = torch.from_numpy(sample['clean'])
        snr = torch.tensor(sample['snr'], dtype=torch.float32)
        
        return {
            'noisy': noisy,
            'clean': clean,
            'snr': snr
        }


def create_dataloaders(batch_size=32, num_train=8000, num_val=1000, num_test=1000,
                       img_size=64, snr_range=(0, 30)):
    """创建数据加载器"""
    train_dataset = ChannelDataset(
        data_type='synthetic',
        num_samples=num_train,
        img_size=img_size,
        snr_range=snr_range,
        is_training=True
    )
    
    val_dataset = ChannelDataset(
        data_type='synthetic',
        num_samples=num_val,
        img_size=img_size,
        snr_range=snr_range,
        is_training=False
    )
    
    test_dataset = ChannelDataset(
        data_type='synthetic',
        num_samples=num_test,
        img_size=img_size,
        snr_range=snr_range,
        is_training=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据生成
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=4,
        num_train=100,
        num_val=20,
        num_test=20
    )
    
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"验证集大小: {len(val_loader.dataset)}")
    print(f"测试集大小: {len(test_loader.dataset)}")
    
    # 测试一个批次
    for batch in train_loader:
        print(f"批次形状 - 噪声输入: {batch['noisy'].shape}")
        print(f"批次形状 - 干净标签: {batch['clean'].shape}")
        print(f"SNR范围: {batch['snr'].min():.2f} - {batch['snr'].max():.2f} dB")
        break

