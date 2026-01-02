import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

# 分析数据集结构
def analyze_dataset():
    data_path = 'e:/jiqixuexi'
    train_path = os.path.join(data_path, 'train')
    test_a_path = os.path.join(data_path, 'test_a')
    test_b_path = os.path.join(data_path, 'test_b')

    # 获取所有类别
    classes = sorted(os.listdir(train_path))
    print(f"类别数量: {len(classes)}")
    print(f"类别列表: {classes}")
    print()

    # 统计每个类别的样本数量
    class_counts = {}
    for cls in classes:
        cls_path = os.path.join(train_path, cls)
        if os.path.isdir(cls_path):
            files = [f for f in os.listdir(cls_path) if f.endswith('.wav')]
            class_counts[cls] = len(files)

    print("训练集每类样本数量:")
    for cls, count in class_counts.items():
        print(f"  {cls}: {count}")
    print()

    total_train = sum(class_counts.values())
    print(f"训练集总样本数: {total_train}")
    print()

    # 统计测试集数量
    test_a_files = [f for f in os.listdir(test_a_path) if f.endswith('.wav')]
    test_b_files = [f for f in os.listdir(test_b_path) if f.endswith('.wav')] if os.path.exists(test_b_path) else []
    
    print(f"测试集A样本数: {len(test_a_files)}")
    print(f"测试集B样本数: {len(test_b_files)}")
    print()

    # 可视化类别分布
    plt.figure(figsize=(12, 6))
    plt.bar(class_counts.keys(), class_counts.values())
    plt.xticks(rotation=45, ha='right')
    plt.title('训练集各类别样本分布')
    plt.ylabel('样本数量')
    plt.tight_layout()
    plt.savefig('e:/jiqixuexi/class_distribution.png')
    print("类别分布图已保存到 class_distribution.png")

if __name__ == '__main__':
    analyze_dataset()
