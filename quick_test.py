"""快速测试脚本 - 验证模型和数据生成是否正常工作"""
import torch
import sys

print("Python版本:", sys.version)
print("PyTorch版本:", torch.__version__)
print("CUDA可用:", torch.cuda.is_available())

# 测试模型
print("\n测试模型...")
try:
    from models.sta_resnet import create_sta_resnet
    model = create_sta_resnet(in_channels=2, num_res_blocks=4, base_channels=64)
    x = torch.randn(2, 2, 64, 64)
    y = model(x)
    print(f"✓ 模型测试通过: 输入 {x.shape} -> 输出 {y.shape}")
except Exception as e:
    print(f"✗ 模型测试失败: {e}")
    sys.exit(1)

# 测试数据生成
print("\n测试数据生成...")
try:
    from data.data_generator import create_dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=4, num_train=20, num_val=10, num_test=10
    )
    batch = next(iter(train_loader))
    print(f"✓ 数据生成测试通过:")
    print(f"  - 噪声输入形状: {batch['noisy'].shape}")
    print(f"  - 干净标签形状: {batch['clean'].shape}")
except Exception as e:
    print(f"✗ 数据生成测试失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n所有测试通过！可以开始训练。")

