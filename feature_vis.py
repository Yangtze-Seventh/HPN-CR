import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from rasterio.errors import NotGeoreferencedWarning
import warnings
import argparse
import rasterio
from collections import OrderedDict

# 忽略不必要的警告
warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
warnings.filterwarnings('ignore', message='.*TIFFReadDirectory.*')
warnings.filterwarnings('ignore', message='.*TIFF.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='rasterio')
os.environ['CPL_LOG'] = '/dev/null'

# 动态导入模型和数据加载器，这需要您的项目结构支持
# 假设脚本在 OSFNet 目录下运行
from model.osfnet_ReARConv_FA_noASPP import osfnet
from dataloader import AlignedDataset, get_train_val_test_filelists

def arg_parse():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Feature Map Visualization Script')
    parser.add_argument('--weight_path', default='backup/osfnet_ReARConv_FA_noASPP_newloss/weight_11.pth', type=str, help='预训练权重路径')
    parser.add_argument('--input_data_folder', type=str, default='./SEN12MS-CR/test/', help='测试数据文件夹路径')
    parser.add_argument('--test_data_list_filepath', type=str, default='./SEN12MS-CR/test/data.csv', help='测试数据列表文件路径')
    parser.add_argument('--output_dir', default='./feature_maps_output', type=str, help='特征图输出目录')
    parser.add_argument('--image_index', default=2063, type=int, help="要可视化的测试图像索引")#3689 2063  898
    parser.add_argument('--load_size', type=int, default=256, help='加载图像的大小')
    args = parser.parse_args()
    return args

# 用于保存特征图的钩子
feature_maps = {}
def get_feature_map(name):
    def hook(model, input, output):
        # 对于元组输出，只取第一个张量
        if isinstance(output, tuple):
            feature_maps[name] = output[0].detach()
        else:
            feature_maps[name] = output.detach()
    return hook

def visualize_and_save_feature_maps(features, output_dir, layer_name, image_name):
    """可视化并保存特征图 - 每个通道单独保存，保持原始分辨率"""
    # 为当前图片和层创建专门的文件夹
    layer_output_dir = os.path.join(output_dir, image_name, layer_name)
    if not os.path.exists(layer_output_dir):
        os.makedirs(layer_output_dir)
    
    features = features.cpu().numpy()
    # B, C, H, W -> C, H, W
    features = features[0]
    
    num_channels = features.shape[0]
    H, W = features.shape[1], features.shape[2]
    
    print(f"Layer {layer_name}: Feature map size = {H}×{W}, Channels = {num_channels}")
    
    # 为每个通道单独保存PNG图片
    for i in range(num_channels):
        # 根据特征图实际尺寸设置figure大小，保持原始分辨率
        fig, ax = plt.subplots(1, 1, figsize=(W/100, H/100))  # 调整比例
        ax.imshow(features[i, :, :], cmap='plasma', interpolation='nearest')  # 使用最近邻插值
        ax.axis('off')  # 移除坐标轴
        
        # 保存时使用原始分辨率
        save_path = os.path.join(layer_output_dir, f'channel_{i+1:03d}.png')
        plt.savefig(save_path, dpi=100, bbox_inches='tight', pad_inches=0)
        plt.close(fig)
    
    print(f"Saved {num_channels} channel feature maps to {layer_output_dir}")

if __name__ == '__main__':
    args = arg_parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 初始化模型
    network = osfnet()

    # 加载权重
    print(f"Loading weights from {args.weight_path}")
    state_dict = torch.load(args.weight_path, map_location='cpu')
    new_state_dict = OrderedDict()
    is_dataparallel_checkpoint = any(['module.' in k for k in state_dict.keys()])
    if is_dataparallel_checkpoint:
        for k, v in state_dict.items():
            name = k[7:]
            new_state_dict[name] = v
        network.load_state_dict(new_state_dict)
    else:
        network.load_state_dict(state_dict)
    
    network.to(device)
    network.eval()

    # --- 在这里选择要可视化的层 ---
    # 您可以通过 print(network) 查看所有可用的层名
    # print(network)
    target_layers = {
        # --- 光学图像空域分支 ---
        'spatial_patch_embed': network.patch_embed_9,
        'spatial_layer1': network.layer1,
        'spatial_layer2': network.layer2,
        'spatial_layer3': network.layer3,

        # --- 光学图像频域分支 ---
        'freq_sdtb1': network.freq_sdtb1,
        'freq_sdtb2': network.freq_sdtb2,
        'freq_sdtb3': network.freq_sdtb3,

        # --- SAR 图像处理分支 ---
        'sar_arconv1': network.arconv1,
        'sar_arconv2': network.arconv2,
        'sar_arconv3': network.arconv3,

        # --- 特征融合模块 ---
        'align_fusion': network.align,
        'se_fusion': network.SELayer1,
        'decoder_fusion1': network.fusion1,
        'decoder_fusion2': network.fusion2,

        # --- 输出模块 ---
        'final_conv': network.final
    }
    
    handles = {}
    for name, layer in target_layers.items():
        handles[name] = layer.register_forward_hook(get_feature_map(name))
    # --------------------------------

    # 加载数据
    _, _, test_filelist = get_train_val_test_filelists(args.test_data_list_filepath)
    test_dataset = AlignedDataset(args, test_filelist)
    
    if args.image_index >= len(test_dataset):
        print(f"错误: image_index {args.image_index} 超出范围，测试集大小为 {len(test_dataset)}")
        exit()

    # 获取单张测试图片
    sample = test_dataset[args.image_index]
    cloudy_img = sample['cloudy_data'].unsqueeze(0).to(device)
    s1_img = sample['s1_data'].unsqueeze(0).to(device)
    image_name = sample['file_name']

    print(f"Processing image: {image_name}")

    # 前向传播
    with torch.no_grad():
        output = network(cloudy_img, s1_img)

    # 移除钩子
    for handle in handles.values():
        handle.remove()

    # 可视化并保存所有捕获的特征图
    for name, features in feature_maps.items():
        visualize_and_save_feature_maps(features, args.output_dir, name, image_name)

    print("\n可视化完成.")