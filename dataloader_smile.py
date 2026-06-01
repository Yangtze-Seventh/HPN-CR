import numpy as np
import torch
import os
from torch.utils.data.dataset import Dataset
import pandas as pd
import rasterio
import csv
from rasterio.errors import NotGeoreferencedWarning
import warnings

# Suppress NotGeoreferencedWarning and all TIFF-related warnings
warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
warnings.filterwarnings('ignore', message='.*TIFFReadDirectory.*')
warnings.filterwarnings('ignore', message='.*TIFF.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='rasterio')
# 抑制所有与 TIFF 相关的警告
import os
os.environ['CPL_LOG'] = '/dev/null'  # 抑制 GDAL/TIFF 底层警告

from utils.feature_detectors import get_cloud_mask

class SMILEDataset(Dataset):
    def __init__(self, opts, filelist, data_split='train'):
        self.opts = opts
        self.filelist = filelist
        self.data_split = data_split
        self.n_images = len(filelist)
        
        print(f"Loaded {self.n_images} images for {data_split} split")

    def __getitem__(self, index):
        filename = self.filelist[index]
        
        # 根据数据分割确定文件夹路径
        if self.data_split == 'train':
            base_folder = os.path.join(self.opts.input_data_folder, 'train')
        elif self.data_split == 'val':
            base_folder = os.path.join(self.opts.input_data_folder, 'val')
        else:  # test
            base_folder = os.path.join(self.opts.input_data_folder, 'test')
            
        cloudfree_path = os.path.join(base_folder, 'L8_cloudfree', filename)
        cloudy_path = os.path.join(base_folder, 'L8_cloudy', filename)
        sar_path = os.path.join(base_folder, 's1', filename)
        
        # 加载图像数据
        s2_cloudfree_data = self.get_opt_image(cloudfree_path).astype('float32')
        s2_cloudy_data = self.get_opt_image(cloudy_path).astype('float32')
        
        if os.path.exists(sar_path):
            s1_data = self.get_sar_image(sar_path).astype('float32')
        else:
            # 如果没有SAR数据，创建零填充的SAR数据
            s1_data = np.zeros((2, s2_cloudy_data.shape[1], s2_cloudy_data.shape[2]), dtype='float32')
            print(f"Warning: No SAR data found for {filename}, using zero padding")
        
        # 计算云覆盖掩膜
        cloud_coverage = get_cloud_mask(s2_cloudy_data, cloud_threshold=0.2, binarize=True)
        
        # 数据已经预归一化到[0,1]，确保数据在[0,1]范围内
        s1_data = np.clip(s1_data, 0, 1)
        s2_cloudfree_data = np.clip(s2_cloudfree_data, 0, 1)
        s2_cloudy_data = np.clip(s2_cloudy_data, 0, 1)
        
        # 转换为torch张量
        s1_data = torch.from_numpy(s1_data)
        cloudy_data = torch.from_numpy(s2_cloudy_data)
        target_data = torch.from_numpy(s2_cloudfree_data)
        
        # 拼接有云图像和SAR数据作为输入
        source_data = torch.concat((cloudy_data, s1_data), dim=0)
        
        results = {
            'cloudy_data': cloudy_data,
            'target': target_data,
            'source': source_data,
            's1_data': s1_data,
            'file_name': filename.replace('.tif', ''),
            'cloud_coverage': cloud_coverage
        }
        
        return results

    def __len__(self):
        return self.n_images

    def get_opt_image(self, path):
        """加载光学图像（6通道）"""
        src = rasterio.open(path, 'r', driver='GTiff')
        image = src.read()
        src.close()
        
        # 处理NaN值
        image[np.isnan(image)] = np.nanmean(image)
        
        # 确保是6通道
        if image.shape[0] != 6:
            print(f"Warning: Expected 6 channels, got {image.shape[0]} in {path}")
            if image.shape[0] > 6:
                image = image[:6]
            else:
                padded_image = np.zeros((6, image.shape[1], image.shape[2]), dtype=image.dtype)
                padded_image[:image.shape[0]] = image
                image = padded_image
        
        return image

    def get_sar_image(self, path):
        """加载SAR图像（2通道）"""
        src = rasterio.open(path, 'r', driver='GTiff')
        image = src.read()
        src.close()
        
        # 处理NaN值
        image[np.isnan(image)] = np.nanmean(image)
        
        # 确保是2通道
        if image.shape[0] != 2:
            print(f"Warning: Expected 2 channels, got {image.shape[0]} in {path}")
            if image.shape[0] > 2:
                image = image[:2]
            else:
                padded_image = np.zeros((2, image.shape[1], image.shape[2]), dtype=image.dtype)
                padded_image[:image.shape[0]] = image
                image = padded_image
                
        return image

def get_train_val_test_filelists(csv_path):
    """从CSV文件读取文件列表并按标签分组"""
    train_files = []
    val_files = []
    test_files = []
    
    with open(csv_path, 'r') as csvfile:
        reader = csv.reader(csvfile)
        for row in reader:
            if len(row) >= 5:  # 新格式：标签,s1,s2_cloudfree,s2_cloudy,文件名
                label, sar_folder, cloudfree_folder, cloudy_folder, filename = row
                
                if label == '1':
                    train_files.append(filename)
                elif label == '2':
                    val_files.append(filename)
                elif label == '3':
                    test_files.append(filename)
    
    return train_files, val_files, test_files

def get_smile_datasets(opts):
    """创建SMILE-CR数据集实例"""
    # 获取文件列表
    train_files, _, _ = get_train_val_test_filelists(opts.train_data_list_filepath)
    _, val_files, _ = get_train_val_test_filelists(opts.val_data_list_filepath)
    _, _, test_files = get_train_val_test_filelists(opts.test_data_list_filepath)
    
    # 创建数据集实例
    train_dataset = SMILEDataset(opts, train_files, data_split='train')
    val_dataset = SMILEDataset(opts, val_files, data_split='val')
    test_dataset = SMILEDataset(opts, test_files, data_split='test')
    
    return train_dataset, val_dataset, test_dataset