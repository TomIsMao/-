import librosa
import numpy as np
import os
from tqdm import tqdm

class AudioFeatureExtractor:
    """音频特征提取器"""

    def __init__(self, sr=22050, n_mfcc=20, n_fft=2048, hop_length=512):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def extract_mfcc(self, y):
        """提取MFCC特征"""
        mfcc = librosa.feature.mfcc(
            y=y, sr=self.sr, n_mfcc=self.n_mfcc,
            n_fft=self.n_fft, hop_length=self.hop_length
        )
        # 计算均值和标准差作为特征
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        return np.concatenate([mfcc_mean, mfcc_std])

    def extract_spectral_features(self, y):
        """提取频谱特征"""
        # 色度特征
        chroma = librosa.feature.chroma_stft(y=y, sr=self.sr)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)

        # 谱质心
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=self.sr)[0]
        spectral_centroid_mean = np.mean(spectral_centroids)
        spectral_centroid_std = np.std(spectral_centroids)

        # 谱滚降点
        spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr)[0]
        spectral_rolloff_mean = np.mean(spectral_rolloff)
        spectral_rolloff_std = np.std(spectral_rolloff)

        # 过零率
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]
        zcr_mean = np.mean(zero_crossing_rate)
        zcr_std = np.std(zero_crossing_rate)

        return np.concatenate([
            chroma_mean, chroma_std,
            [spectral_centroid_mean, spectral_centroid_std],
            [spectral_rolloff_mean, spectral_rolloff_std],
            [zcr_mean, zcr_std]
        ])

    def extract_all_features(self, audio_path):
        """提取所有特征"""
        try:
            # 加载音频文件
            y, sr = librosa.load(audio_path, sr=self.sr)

            # 提取各种特征
            mfcc_features = self.extract_mfcc(y)
            spectral_features = self.extract_spectral_features(y)

            # 拼接所有特征
            all_features = np.concatenate([mfcc_features, spectral_features])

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
