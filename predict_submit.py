import os
import pandas as pd
import numpy as np
from audio_feature_extractor import AudioFeatureExtractor
from train_model import AudioClassifier

def predict_test_set(test_dir, model_path, output_path, model_type='random_forest'):
    """预测测试集并生成提交文件"""

    print("=" * 60)
    print("测试集预测")
    print("=" * 60)

    # 加载模型
    classifier = AudioClassifier(model_type=model_type)
    classifier.load_model(model_path)

    # 初始化特征提取器
    extractor = AudioFeatureExtractor(sr=22050, n_mfcc=20)

    # 提取测试集特征
    print(f"\n提取测试集特征: {test_dir}")
    features, filenames = extractor.extract_features_from_directory(test_dir)

    print(f"测试集样本数: {len(features)}")
    print(f"特征维度: {features.shape[1]}")

    # 预测
    print("\n开始预测...")
    predictions = classifier.predict(features)

    # 将预测的索引转换为类别名称
    predicted_labels = [classifier.class_names[idx] for idx in predictions]

    # 创建DataFrame
    submit_df = pd.DataFrame({
        'name': filenames,
        'label': predicted_labels
    })

    # 保存提交文件
    submit_df.to_csv(output_path, index=False)
    print(f"\n提交文件已保存到: {output_path}")
    print(f"提交文件前5行:")
    print(submit_df.head())

    # 统计预测分布
    print("\n预测类别分布:")
    label_counts = submit_df['label'].value_counts().sort_index()
    for label, count in label_counts.items():
        print(f"  {label}: {count}")

    return submit_df

def main():
    # 预测test_a
    print("\n预测 test_a 数据集...")
    predict_test_set(
        test_dir='e:/jiqixuexi/test_a',
        model_path='e:/jiqixuexi/rf_model.pkl',
        output_path='e:/jiqixuexi/submit_test_a.csv',
        model_type='random_forest'
    )

    # 预测test_b
    if os.path.exists('e:/jiqixuexi/test_b'):
        print("\n预测 test_b 数据集...")
        predict_test_set(
            test_dir='e:/jiqixuexi/test_b',
            model_path='e:/jiqixuexi/rf_model.pkl',
            output_path='e:/jiqixuexi/submit_test_b.csv',
            model_type='random_forest'
        )

if __name__ == '__main__':
    main()
