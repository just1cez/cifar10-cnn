"""GPU 环境自检：验证 PyTorch 能在本机 GPU 上完整跑通一次训练循环。

打印 PyTorch / CUDA 版本与显卡信息，并用随机数据在 GPU 上执行 100 步
前向-反向-更新，确认环境可用。
"""

import time

import torch


def main():
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\n[!] 未检测到可用 CUDA。请确认：")
        print("    - 已安装 CUDA 构建版的 PyTorch（而非 CPU 版）；")
        print("    - 存在可用的 NVIDIA GPU 且驱动正常。")
        return

    print(f"CUDA (build)    : {torch.version.cuda}")
    print(f"Device          : {torch.cuda.get_device_name(0)}")
    cc = torch.cuda.get_device_capability(0)
    print(f"Compute cap.    : sm_{cc[0]}{cc[1]}")

    device = "cuda"

    # 极小模型 + 随机数据，仅用于验证训练循环可在 GPU 上跑通
    model = torch.nn.Sequential(
        torch.nn.Linear(1000, 1000),
        torch.nn.ReLU(),
        torch.nn.Linear(1000, 10),
    ).to(device)
    x = torch.randn(256, 1000, device=device)
    y = torch.randint(0, 10, (256,), device=device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()

    try:
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(100):
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = time.time() - t0
    except RuntimeError as e:
        print(f"\n[!] GPU 运算失败：{e}")
        print("    若提示 'no kernel image' / 'sm_120'，说明当前 PyTorch 不支持该架构，")
        print("    请安装基于 CUDA 12.8+ 构建的版本（见 README）。")
        return

    print(f"\n[OK] 100 training steps completed, loss={loss.item():.4f}, {dt:.2f}s")


if __name__ == "__main__":
    main()
