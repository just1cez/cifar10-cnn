"""
sanity_check.py — 验证 RTX 5080 上的 PyTorch GPU 环境是否可用。

本周唯一目标：这个脚本打印出 "CUDA 可用: True" 和显卡名，并跑完 100 步训练。
一次性诊断脚本，环境验证通过后即可放心开始写 src/ 里的正式代码。
"""

import time

import torch


def main():
    print(f"PyTorch 版本 : {torch.__version__}")
    print(f"CUDA 可用    : {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("\n[!] 没检测到 CUDA。排查方向：")
        print("    - 是否在 Windows(RTX 5080)上跑？MacBook 无法用 CUDA。")
        print("    - PyTorch 是否装了 CUDA 版(而非 CPU 版)？见 README 安装说明。")
        return

    print(f"编译 CUDA 版 : {torch.version.cuda}")
    print(f"检测到显卡   : {torch.cuda.get_device_name(0)}")
    cc = torch.cuda.get_device_capability(0)
    print(f"计算能力     : sm_{cc[0]}{cc[1]}")

    device = "cuda"

    # 极小模型 + 随机数据，只为验证 GPU 能完整跑通训练循环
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
            loss = loss_fn(model(x), y)  # 前向
            loss.backward()              # 反向传播
            opt.step()                   # 更新参数
        torch.cuda.synchronize()
        dt = time.time() - t0
    except RuntimeError as e:
        print(f"\n[!] GPU 运算失败：{e}")
        print("    若提示 'no kernel image' / 'sm_120'，说明 PyTorch 版本太旧，")
        print("    不支持 Blackwell(50 系)。请装 CUDA 12.8+ 的 PyTorch，见 README。")
        return

    print(f"\n[OK] 训练 100 步完成，loss={loss.item():.4f}，耗时 {dt:.2f}s")
    print("     环境验证通过 —— 可以开始写 src/data.py 了。")


if __name__ == "__main__":
    main()
