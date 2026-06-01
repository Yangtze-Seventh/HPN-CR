#为SMILE-CR数据集创建CSV文件，按照原始SEN12MS-CR格式
import os   
import glob
import csv

def create_smile_csv_files(data_folder):
    """为SMILE-CR数据集创建CSV文件，按照原始SEN12MS-CR格式"""
    
    # 处理test文件夹 - 生成测试集CSV
    test_folder = os.path.join(data_folder, 'test')
    test_cloudfree_folder = os.path.join(test_folder, 'L8_cloudfree')
    test_cloudy_folder = os.path.join(test_folder, 'L8_cloudy')
    test_sar_folder = os.path.join(test_folder, 's1')
    
    test_files = []
    if os.path.exists(test_cloudfree_folder):
        cloudfree_files = sorted(glob.glob(os.path.join(test_cloudfree_folder, '*.tif')))
        for cloudfree_path in cloudfree_files:
            filename = os.path.basename(cloudfree_path)
            cloudy_path = os.path.join(test_cloudy_folder, filename)
            sar_path = os.path.join(test_sar_folder, filename)
            
            # 检查对应的有云图像和SAR图像是否存在
            if os.path.exists(cloudy_path) and os.path.exists(sar_path):
                test_files.append(filename)
    
    # 创建测试集CSV - 每行格式：标签,s1,s2_cloudfree,s2_cloudy,文件名
    test_csv_path = os.path.join(data_folder, 'test_data.csv')
    with open(test_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for filename in test_files:
            writer.writerow(['3', 's1', 'L8_cloudfree', 'L8_cloudy', filename])
    
    # 处理val文件夹 - 生成验证集CSV
    val_folder = os.path.join(data_folder, 'val')
    val_cloudfree_folder = os.path.join(val_folder, 'L8_cloudfree')
    val_cloudy_folder = os.path.join(val_folder, 'L8_cloudy')
    val_sar_folder = os.path.join(val_folder, 's1')
    
    val_files = []
    if os.path.exists(val_cloudfree_folder):
        val_cloudfree_files = sorted(glob.glob(os.path.join(val_cloudfree_folder, '*.tif')))
        for cloudfree_path in val_cloudfree_files:
            filename = os.path.basename(cloudfree_path)
            cloudy_path = os.path.join(val_cloudy_folder, filename)
            sar_path = os.path.join(val_sar_folder, filename)
            
            # 检查对应的有云图像和SAR图像是否存在
            if os.path.exists(cloudy_path) and os.path.exists(sar_path):
                val_files.append(filename)
    
    # 创建验证集CSV - 每行格式：标签,s1,s2_cloudfree,s2_cloudy,文件名
    val_csv_path = os.path.join(data_folder, 'val_data.csv')
    with open(val_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for filename in val_files:
            writer.writerow(['2', 's1', 'L8_cloudfree', 'L8_cloudy', filename])
    
    # 检查是否有train文件夹（如果存在的话）
    train_folder = os.path.join(data_folder, 'train')
    train_files = []
    train_csv_path = os.path.join(data_folder, 'train_data.csv')
    
    if os.path.exists(train_folder):
        train_cloudfree_folder = os.path.join(train_folder, 'L8_cloudfree')
        train_cloudy_folder = os.path.join(train_folder, 'L8_cloudy')
        train_sar_folder = os.path.join(train_folder, 's1')
        
        if os.path.exists(train_cloudfree_folder):
            train_cloudfree_files = sorted(glob.glob(os.path.join(train_cloudfree_folder, '*.tif')))
            for cloudfree_path in train_cloudfree_files:
                filename = os.path.basename(cloudfree_path)
                cloudy_path = os.path.join(train_cloudy_folder, filename)
                sar_path = os.path.join(train_sar_folder, filename)
                
                if os.path.exists(cloudy_path) and os.path.exists(sar_path):
                    train_files.append(filename)
        
        # 创建训练集CSV
        with open(train_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            for filename in train_files:
                writer.writerow(['1', 's1', 'L8_cloudfree', 'L8_cloudy', filename])
    else:
        # 如果没有train文件夹，使用test文件夹的数据作为训练数据
        print("Warning: No train folder found, using test data for training")
        with open(train_csv_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            for filename in test_files:
                writer.writerow(['1', 's1', 'L8_cloudfree', 'L8_cloudy', filename])
        train_files = test_files
    
    print(f"Created CSV files:")
    print(f"  Train: {train_csv_path} ({len(train_files)} files)")
    print(f"  Val: {val_csv_path} ({len(val_files)} files)")
    print(f"  Test: {test_csv_path} ({len(test_files)} files)")
    
    return train_csv_path, val_csv_path, test_csv_path

if __name__ == '__main__':
    create_smile_csv_files('/remote-home/shr/HPN-CR-main/SMILE-CR')