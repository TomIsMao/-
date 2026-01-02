import librosa
import numpy as np
import os
from tqdm import tqdm

class AudioFeatureExtractorV2:
    """增强版音频特征提取器"""

    def __init__(self, sr=22050, n_mfcc=20, n_fft=2048, hop_length=512):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def extract_mfcc(self, y):
        """提取MFCC特征及其差分"""
        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=self.n_mfcc,
                                   n_fft=self.n_fft, hop_length=self.hop_length)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)

        # MFCC一阶差分
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta_mean = np.mean(mfcc_delta, axis=1)
        mfcc_delta_std = np.std(mfcc_delta, axis=1)

        # MFCC二阶差分
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        mfcc_delta2_mean = np.mean(mfcc_delta2, axis=1)
        mfcc_delta2_std = np.std(mfcc_delta2, axis=1)

        return np.concatenate([mfcc_mean, mfcc_std,
                              mfcc_delta_mean, mfcc_delta_std,
                              mfcc_delta2_mean, mfcc_delta2_std])

    def extract_spectral_features(self, y):
        """提取频谱特征"""
        features = []

        # 色度特征
        chroma = librosa.feature.chroma_stft(y=y, sr=self.sr)
        features.extend([np.mean(chroma), np.std(chroma)])
        features.extend(np.mean(chroma, axis=1))
        features.extend(np.std(chroma, axis=1))

        # 谱质心
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=self.sr)[0]
        features.extend([np.mean(spectral_centroids), np.std(spectral_centroids),
                       np.median(spectral_centroids), np.min(spectral_centroids), np.max(spectral_centroids)])

        # 谱带宽
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=self.sr)[0]
        features.extend([np.mean(spectral_bandwidth), np.std(spectral_bandwidth)])

        # 谱滚降点
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr)[0]
        features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])

        # 过零率
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
        features.extend([np.mean(zero_crossing_rate), np.std(zero_crossing_rate),
                       np.median(zero_crossing_rate)])

        # 短时能量
        energy = librosa.feature.rms(y=y)[0]
        features.extend([np.mean(energy), np.std(energy),
                       np.median(energy), np.min(energy), np.max(energy)])

        return np.array(features)

    def extract_temporal_features(self, y):
        """提取时域特征"""
        features = []

        # 音频时长
        duration = len(y) / self.sr
        features.append(duration)

        # 波形统计特征
        features.extend([np.mean(y), np.std(y), np.median(y)])
        features.extend([np.min(y), np.max(y), np.ptp(y)])  # range

        # 偏度和峰度
        from scipy.stats import skew, kurtosis
        features.append(skew(y))
        features.append(kurtosis(y))

        # RMS能量
        rms = np.sqrt(np.mean(y**2))
        features.append(rms)

        return np.array(features)

    def extract_all_features(self, audio_path):
        """提取所有特征"""
        try:
            # 加载音频文件，确保固定长度
            y, sr = librosa.load(audio_path, sr=self.sr)

            # 固定长度填充或截断（5秒）
            target_length = 5 * self.sr
            if len(y) < target_length:
                y = np.pad(y, (0, target_length - len(y)), mode='constant')
            else:
                y = y[:target_length]

            # 提取各种特征
            mfcc_features = self.extract_mfcc(y)
            spectral_features = self.extract_spectral_features(y)
            temporal_features = self.extract_temporal_features(y)

            # 拼接所有特征
            all_features = np.concatenate([mfcc_features, spectral_features, temporal_features])

            return all_features
        except Exception as e:
            print(f"处理文件 {audio_path} 时出错: {e}")
            return None

    def extract_features_from_directory(self, directory, label=None):
        """从目录中提取所有音频文件的特征"""
        features = []
        filenames = []

        files = [f for f in os.listdir(directory) if f.endswith('.wav')]

        for filename in tqdm(files, desc=f"处理 {os.path.basename(directory)}"):
            filepath = os.path.join(directory, filename)
            feature = self.extract_all_features(filepath)

            if feature is not None:
                features.append(feature)
                filenames.append(filename)

        return np.array(features), filenames

    def extract_training_data(self, train_dir):
        """提取训练数据"""
        all_features = []
        all_labels = []
        all_filenames = []

        classes = sorted(os.listdir(train_dir))
        class_to_idx = {cls: idx for idx, cls in enumerate(classes)}

        for cls in tqdm(classes, desc="提取训练集特征"):
            cls_dir = os.path.join(train_dir, cls)
            if os.path.isdir(cls_dir):
                features, filenames = self.extract_features_from_directory(cls_dir)
                all_features.append(features)
                all_labels.extend([class_to_idx[cls]] * len(features))
                all_filenames.extend(filenames)

        X = np.vstack(all_features)
        y = np.array(all_labels)

        return X, y, class_to_idx, all_filenames
