import os
import subprocess
import pandas as pd
import torch
from pathlib import Path

from models import build_model
from utils.efficiency import compute_model_efficiency

# 1. 实验配置设定
# 我们排除了 "MSNCA"，加入所有新模型
MODELS_TO_RUN = ["CGMFNet", "HybridSN", "A2S2KResNet", "DAMNet", "CTMixer", "SSFTTnet"]
DATASETS = ["WLK"]  # 你可以在这里加入 "IP", "PU" 跑全套数据集"SA","IP","PU","WLK"





def main():
    print(f"🚀 开始批量实验，共计 {len(MODELS_TO_RUN) * len(DATASETS)} 个任务...\n")

    # [阶段 1]：遍历执行训练和出图
    for ds in DATASETS:
        for model in MODELS_TO_RUN:
            print("=" * 60)
            print(f"🌟 正在运行任务: 数据集 [{ds}] | 模型 [{model}]")
            print("=" * 60)

            # 1.1 执行训练脚本
            # 相当于在终端输入: python train.py --model_name XX --dataset XX
            train_cmd = ["python", "train.py", "--model_name", model, "--dataset", ds]
            print(f"[Run] {' '.join(train_cmd)}")
            subprocess.run(train_cmd, check=True)

            # 1.2 执行全图渲染脚本
            # 相当于在终端输入: python generate_maps.py --model_name XX --dataset XX
            map_cmd = ["python", "generate_maps.py", "--model_name", model, "--dataset", ds]
            print(f"[Run] {' '.join(map_cmd)}")
            subprocess.run(map_cmd, check=True)

            print(f"✅ 任务 {model} on {ds} 完成！\n")

    # [阶段 2]：自动统计所有模型的参数量、MFLOPs 和 推理延迟 (为论文表格准备)
    print("\n" + "=" * 60)
    print("📊 开始评估模型硬件效率 (Params, MFLOPs, Latency)...")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    efficiency_records = []

    # 假设 PCA/FA 降维后通道数为 3 (如果是其他值请修改)
    in_channels = 3
    num_classes = 16

    for model_name in MODELS_TO_RUN:
        try:
            # 实例化模型
            model = build_model(model_name, in_channels=in_channels, num_classes=num_classes).to(device)
            # CTMixer 和 HybridSN 可能会用到 3D 卷积填充，需要特定的输入尺寸
            input_shape = (1, in_channels, 15, 15)

            metrics = compute_model_efficiency(model, input_shape, device, iterations=50, warmup=10)
            metrics["Model"] = model_name
            efficiency_records.append(metrics)
            print(f"[{model_name}] 评估完毕.")
        except Exception as e:
            print(f"[WARN] 评估 {model_name} 效率时出错: {e}")

    if efficiency_records:
        df = pd.DataFrame(efficiency_records)
        # 调整列顺序
        cols = ["Model", "Params(K)", "MFLOPs", "Latency(ms)", "Inference Time(s)"]
        df = df[[c for c in cols if c in df.columns]]

        save_path = Path("result/efficiency_comparison.csv")
        save_path.parent.mkdir(exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"\n🎉 硬件效率对比表已保存至: {save_path}")
        print(df.to_markdown(index=False))  # 在终端直接打印出 Markdown 表格，方便直接复制进论文


if __name__ == "__main__":
    main()