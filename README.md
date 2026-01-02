# 食物声音识别比赛解决方案

## 项目简介
本方案用于天池"零基础入门语音识别-食物声音识别"比赛，使用传统机器学习方法对20种不同食物的咀嚼声音进行分类。

## 数据集说明
- **train/**: 训练集，包含20个类别，每个类别包含多个.wav音频文件
- **test_a/**: 测试集A，用于最终提交
- **test_b/**: 测试集B（如果存在）

## 20个食物类别
aloe, burger, cabbage, candied_fruits, carrots, chips, chocolate, drinks, fries, grapes, gummies, ice-cream, jelly, noodles, pickles, pizza, ribs, salmon, soup, wings

## 环境要求
```bash
pip install librosa numpy pandas scikit-learn matplotlib seaborn joblib tqdm soundfile
```

或使用 requirements.txt:
```bash
pip install -r requirements.txt
```

## 使用方法

### 方式1: 一键运行（推荐）
```bash
python run_all.py
```

### 方式2: 分步运行
```bash
# 步骤1: 数据分析
python data_analysis.py

# 步骤2: 特征提取与模型训练
python train_model.py

# 步骤3: 预测测试集
python predict_submit.py
```

## 项目文件说明

### 核心文件
1. **data_analysis.py** - 数据分析脚本
   - 统计各类别样本数量
   - 生成类别分布图

2. **audio_feature_extractor.py** - 音频特征提取器
   - MFCC特征（20维 × 2 = 40维）
   - 色度特征（12维 × 2 = 24维）
   - 谱质心、谱滚降点、过零率（6维）
   - 总计约70维特征

3. **train_model.py** - 模型训练脚本
   - 随机森林分类器（200棵树）
   - SVM分类器（RBF核）
   - 5折交叉验证
   - 生成混淆矩阵

4. **predict_submit.py** - 预测提交脚本
   - 加载训练好的模型
   - 对测试集进行预测
   - 生成符合比赛格式的CSV文件

5. **run_all.py** - 一键运行脚本

### 输出文件
- `class_distribution.png` - 训练集类别分布图
- `confusion_matrix.png` - 混淆矩阵可视化
- `rf_model.pkl` - 随机森林模型文件
- `svm_model.pkl` - SVM模型文件
- `submit_test_a.csv` - 测试集A预测结果（提交文件）
- `submit_test_b.csv` - 测试集B预测结果（如果存在）

## 提交格式

比赛要求的提交格式（sample_submit.csv）:
```csv
name,label
DP2R8P7KJK.wav,cabbage
3ITH5DYEUI.wav,grapes
O91I9CHZBZ.wav,noodles
AH2AXWMRAP.wav,ice-cream
```

程序会自动生成符合该格式的文件。

## 评估标准
- **准确率（Accuracy）**: 预测正确的样本数占总样本数的比例

## 技术方案

### 特征提取
使用librosa库提取音频特征：
1. **MFCC（Mel-Frequency Cepstral Coefficients）**
   - 20个系数
   - 计算均值和标准差作为特征（共40维）

2. **色度特征（Chroma）**
   - 12个色度频带
   - 计算均值和标准差（共24维）

3. **其他频谱特征**
   - 谱质心（Spectral Centroid）
   - 谱滚降点（Spectral Rolloff）
   - 过零率（Zero Crossing Rate）
   - 各计算均值和标准差（共6维）

### 模型选择
1. **随机森林**
   - 优点: 对特征不敏感，不容易过拟合
   - 参数: n_estimators=200, max_depth=20

2. **支持向量机（SVM）**
   - 优点: 在高维空间表现良好
   - 参数: kernel='rbf', C=10, gamma='scale'

### 数据预处理
- StandardScaler标准化特征
- 80%训练集，20%验证集
- 分层抽样确保类别平衡

## 天池实验室使用说明

### 1. 创建Notebook
在天池实验室赛事页创建Notebook，会自动挂载数据集

### 2. 上传代码
将以下文件上传到DSW:
- data_analysis.py
- audio_feature_extractor.py
- train_model.py
- predict_submit.py
- run_all.py
- requirements.txt

### 3. 安装依赖
在DSW的代码单元格中运行:
```python
!pip install librosa numpy pandas scikit-learn matplotlib seaborn joblib tqdm soundfile
```

### 4. 修改路径
如果数据集在download目录，需要修改代码中的路径:
```python
train_dir = 'download/train'  # 原来是 'e:/jiqixuexi/train'
test_dir = 'download/test_a'  # 原来是 'e:/jiqixuexi/test_a'
```

### 5. 运行代码
创建一个新的Notebook或.ipynb文件，将run_all.py的代码复制进去运行。

### 6. 下载提交文件
运行完成后，下载submit_test_a.csv文件即可提交。

## 代码提交要求

比赛要求提交的文件包括:
1. **ipynb文件** - 可以在DSW复现最优成绩的代码
2. **最后提交得分截图.png** - 提交得到的成绩截图
3. **排行榜得分截图.png** - B榜排名及成绩截图

压缩包命名格式:
```
零基础入门语音识别-食物声音识别_top_名次_姓名.zip
```

## 注意事项

1. **不能使用外部数据集**
2. **不能使用非公开预训练模型**（公开的如ImageNet、COCO可以使用）
3. **不建议使用伪标签**
4. **代码需要在DSW环境下可复现**
5. **数据默认在download目录**

## 进阶优化方向

如果需要提升准确率，可以考虑：
1. 增加更多音频特征（如短时傅里叶变换、小波变换）
2. 使用深度学习模型（CNN、ResNet、AudioNet）
3. 数据增强（添加噪声、时间拉伸、音调变换）
4. 特征选择和降维（PCA、LDA）
5. 集成学习（多个模型融合）
6. 超参数调优（GridSearch、Bayesian Optimization）

## 常见问题

**Q1: 运行时提示找不到librosa?**
A: 先安装依赖 `pip install librosa`

**Q2: 内存不足?**
A: 使用train_sample文件夹进行小规模测试，或者分批次处理

**Q3: 准确率不够高?**
A: 尝试调整模型参数，或者增加更多特征

**Q4: DSW中如何切换GPU?**
A: 在CPU环境下下载好数据集后，在右上角切换到GPU环境

## 联系方式
如有问题，请在比赛论坛或官方邮箱咨询。
