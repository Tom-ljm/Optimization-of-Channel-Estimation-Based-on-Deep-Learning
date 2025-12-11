"""检查点文件查看工具

用于查看PyTorch模型检查点(.pth)文件的详细信息，包括：
- 文件大小
- 训练信息（epoch、loss等）
- 模型参数详情
- 优化器信息
- 多个检查点的对比
"""

import torch
import os
from collections import OrderedDict


def inspect_checkpoint(checkpoint_path):
    """查看检查点文件的详细信息"""
    
    if not os.path.exists(checkpoint_path):
        print(f"错误: 文件不存在: {checkpoint_path}")
        return
    
    print("="*60)
    print(f"检查点文件: {checkpoint_path}")
    print("="*60)
    
    # 获取文件大小
    file_size = os.path.getsize(checkpoint_path) / (1024 * 1024)  # MB
    print(f"文件大小: {file_size:.2f} MB")
    print()
    
    # 加载检查点
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
    except Exception as e:
        print(f"错误: 无法加载检查点文件: {e}")
        return
    
    # 显示检查点的键
    print("检查点包含的键:")
    print("-" * 60)
    for key in checkpoint.keys():
        print(f"  - {key}")
    print()
    
    # 显示训练信息
    if 'epoch' in checkpoint:
        print(f"训练信息:")
        print("-" * 60)
        print(f"  Epoch: {checkpoint['epoch']}")
        if 'loss' in checkpoint:
            print(f"  损失值: {checkpoint['loss']:.6f}")
        print()
    
    # 显示模型参数信息
    if 'model_state_dict' in checkpoint:
        print("模型参数信息:")
        print("-" * 60)
        state_dict = checkpoint['model_state_dict']
        
        # 统计参数
        total_params = 0
        trainable_params = 0
        
        print(f"  参数层数: {len(state_dict)}")
        print()
        print("  各层参数详情 (前10层):")
        
        for name, param in list(state_dict.items())[:10]:  # 显示前10层
            param_size = param.numel()
            total_params += param_size
            trainable_params += param_size
            print(f"    {name:50s} | 形状: {str(list(param.shape)):30s} | 参数量: {param_size:>10,}")
        
        if len(state_dict) > 10:
            print(f"    ... (还有 {len(state_dict) - 10} 层)")
            # 计算剩余参数
            for name, param in list(state_dict.items())[10:]:
                total_params += param.numel()
                trainable_params += param.numel()
        
        print()
        print(f"  总参数量: {total_params:,}")
        print(f"  可训练参数量: {trainable_params:,}")
        print()
    
    # 显示优化器信息
    if 'optimizer_state_dict' in checkpoint:
        print("优化器信息:")
        print("-" * 60)
        opt_state = checkpoint['optimizer_state_dict']
        if 'param_groups' in opt_state:
            print(f"  优化器类型: {type(opt_state).__name__}")
            if len(opt_state['param_groups']) > 0:
                pg = opt_state['param_groups'][0]
                print(f"  学习率: {pg.get('lr', 'N/A')}")
                print(f"  权重衰减: {pg.get('weight_decay', 'N/A')}")
                print(f"  参数组数: {len(opt_state['param_groups'])}")
        print()
    
    # 显示其他信息
    other_keys = [k for k in checkpoint.keys() 
                  if k not in ['model_state_dict', 'optimizer_state_dict', 'epoch', 'loss']]
    if other_keys:
        print("其他信息:")
        print("-" * 60)
        for key in other_keys:
            value = checkpoint[key]
            if isinstance(value, (int, float, str)):
                print(f"  {key}: {value}")
            elif isinstance(value, torch.Tensor):
                print(f"  {key}: Tensor, 形状: {value.shape}")
            else:
                print(f"  {key}: {type(value).__name__}")
        print()
    
    print("="*60)


def compare_checkpoints(checkpoint_paths):
    """比较多个检查点文件"""
    print("="*60)
    print("检查点比较")
    print("="*60)
    
    results = []
    for path in checkpoint_paths:
        if os.path.exists(path):
            try:
                checkpoint = torch.load(path, map_location='cpu')
                info = {
                    'path': os.path.basename(path),
                    'epoch': checkpoint.get('epoch', 'N/A'),
                    'loss': checkpoint.get('loss', 'N/A'),
                    'size_mb': os.path.getsize(path) / (1024 * 1024)
                }
                results.append(info)
            except Exception as e:
                print(f"警告: 无法加载 {path}: {e}")
    
    if not results:
        print("没有可比较的检查点文件")
        return
    
    # 打印比较表
    print(f"{'文件名':<40} {'Epoch':<10} {'Loss':<15} {'大小(MB)':<10}")
    print("-" * 60)
    for info in results:
        loss_str = f"{info['loss']:.6f}" if isinstance(info['loss'], (int, float)) else str(info['loss'])
        print(f"{info['path']:<40} {str(info['epoch']):<10} {loss_str:<15} {info['size_mb']:.2f}")
    print("="*60)


def list_all_layers(checkpoint_path, max_layers=None):
    """列出检查点中所有层的详细信息"""
    if not os.path.exists(checkpoint_path):
        print(f"错误: 文件不存在: {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model_state_dict' not in checkpoint:
        print("检查点中没有模型参数")
        return
    
    state_dict = checkpoint['model_state_dict']
    total_params = 0
    
    print("="*80)
    print(f"所有层的详细信息: {os.path.basename(checkpoint_path)}")
    print("="*80)
    print(f"{'层名称':<50} {'形状':<25} {'参数量':>15}")
    print("-" * 80)
    
    layers_to_show = list(state_dict.items())
    if max_layers:
        layers_to_show = layers_to_show[:max_layers]
    
    for name, param in layers_to_show:
        param_size = param.numel()
        total_params += param_size
        shape_str = str(list(param.shape))
        print(f"{name:<50} {shape_str:<25} {param_size:>15,}")
    
    if max_layers and len(state_dict) > max_layers:
        # 计算剩余参数
        for name, param in list(state_dict.items())[max_layers:]:
            total_params += param.numel()
        print(f"{'... (还有更多层)':<50} {'':<25} {'':>15}")
    
    print("-" * 80)
    print(f"{'总计':<50} {'':<25} {total_params:>15,}")
    print("="*80)


if __name__ == "__main__":
    import sys
    import glob
    
    # 默认检查点路径
    default_path = "checkpoints/quick_test_model.pth"
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        checkpoint_path = default_path
    
    # 特殊命令
    if len(sys.argv) > 1 and sys.argv[1] == '--list-all':
        # 列出所有层的详细信息
        path = sys.argv[2] if len(sys.argv) > 2 else default_path
        max_layers = int(sys.argv[3]) if len(sys.argv) > 3 else None
        list_all_layers(path, max_layers)
    elif os.path.isdir(checkpoint_path):
        # 如果是目录，列出所有检查点
        checkpoints = glob.glob(os.path.join(checkpoint_path, "*.pth"))
        if checkpoints:
            print(f"找到 {len(checkpoints)} 个检查点文件\n")
            compare_checkpoints(checkpoints)
            print("\n" + "="*60)
            print("查看第一个检查点的详细信息:")
            print("="*60 + "\n")
            inspect_checkpoint(checkpoints[0])
        else:
            print(f"目录 {checkpoint_path} 中没有找到 .pth 文件")
    else:
        # 查看单个检查点
        inspect_checkpoint(checkpoint_path)
        
        # 如果同目录下有其他检查点，提供比较
        if os.path.isfile(checkpoint_path):
            checkpoint_dir = os.path.dirname(checkpoint_path)
            if checkpoint_dir:
                other_checkpoints = [f for f in glob.glob(os.path.join(checkpoint_dir, "*.pth")) 
                                   if f != checkpoint_path]
            else:
                other_checkpoints = [f for f in glob.glob("*.pth") if f != checkpoint_path]
            
            if other_checkpoints:
                print("\n")
                compare_checkpoints([checkpoint_path] + other_checkpoints)

