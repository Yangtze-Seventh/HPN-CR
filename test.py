###适用于SMILE-CR数据集的测试脚本
import os
import torch
# 在导入其他库之前先抑制警告
import warnings
from rasterio.errors import NotGeoreferencedWarning
warnings.filterwarnings('ignore', category=NotGeoreferencedWarning)
warnings.filterwarnings('ignore', message='.*TIFFReadDirectory.*')
warnings.filterwarnings('ignore', message='.*TIFF.*')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='rasterio')
os.environ['CPL_LOG'] = '/dev/null'  # 抑制 GDAL/TIFF 底层警告

from torch.utils.data import DataLoader
from utils.common import AverageMeter
from utils.metric import *
from model.smile_osfnet_ReARConv_FA_noASPP import osfnet
from dataloader_smile import SMILEDataset, get_train_val_test_filelists
from tqdm import tqdm
import warnings
import argparse
import os
import torch
import rasterio
from loss import ColorAngleLoss
from loss_colorloss_smile import sl1_ssim_sam_loss
#添加log记录
import sys
from log import Logger
sys.stdout = Logger("log", sys.stdout)
sys.stderr = Logger("log", sys.stderr)

def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_workers', default=6, type=int, help='number of workers')
    parser.add_argument('--load_size', type=int, default=512)
    parser.add_argument('--batch_size', default=1, type=int, help='')
    parser.add_argument('--input_data_folder', type=str, default='SMILE-CR')
    parser.add_argument('--data_list_filepath', type=str, default='SMILE-CR/test/test_data.csv')
    parser.add_argument('--is_use_cloudmask', type=bool, default=False)
    parser.add_argument('--is_test', type=bool, default=False)
    parser.add_argument('--output_root_dir', type=str, default='./finaltest/SMILE_UnCR', help='Root directory to save output images')
    args = parser.parse_args()
    return args

warnings.filterwarnings("ignore", category=UserWarning)

def eval(eval_loader, network, save_images=False, output_dir=None, device=None):
    PSNR = AverageMeter()
    SSIM = AverageMeter()
    SAM = AverageMeter()
    MAE = AverageMeter()
    COLOR_ANGLE = AverageMeter()

    # Initialize AverageMeters for each band (SMILE数据集为6通道)
    num_bands = 6
    psnr_per_band = [AverageMeter() for _ in range(num_bands)]
    ssim_per_band = [AverageMeter() for _ in range(num_bands)]
    sam_per_band = [AverageMeter() for _ in range(num_bands)]
    mae_per_band = [AverageMeter() for _ in range(num_bands)]
    color_angle_per_band = [AverageMeter() for _ in range(num_bands)]

    color_angle_loss_fn = ColorAngleLoss().to(device)  # 实例化损失
    
    if save_images and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    network.eval()
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc='Evaluating', unit="batch"):
                source_img = batch['cloudy_data'].to(device)
                target_img = batch['target'].to(device)
                s1_img = batch['s1_data'].to(device)
                idx_img = batch['file_name']
                output = network(source_img, s1_img).clamp_(0, 1)

                if save_images and output_dir:
                    for i in range(output.size(0)):
                        ms_output = output[i].cpu().numpy()
                        tif_path = os.path.join(output_dir, f"{idx_img[i]}.tif")
                        _, H, W = ms_output.shape
                        # 注意：这里改为6通道
                        with rasterio.open(
                            tif_path, 'w', driver='GTiff', height=H, width=W, count=6, dtype=ms_output.dtype
                        ) as dst:
                            for band in range(6):
                                dst.write(ms_output[band], band + 1)
                
                # Calculate metrics for each band
                for c in range(num_bands):
                    target_band = target_img[:, c:c+1, :, :]
                    output_band = output[:, c:c+1, :, :]
                    psnr_per_band[c].update(Psnr(target_band, output_band))
                    ssim_per_band[c].update(Ssim(target_band, output_band))
                    mae_per_band[c].update(Mae(target_band, output_band))
                    sam_per_band[c].update(Sam(target_band, output_band))
                    color_angle_per_band[c].update(color_angle_loss_fn(output_band, target_band).item())

                PSNR.update(Psnr(target_img, output))
                SSIM.update(Ssim(target_img, output))
                MAE.update(Mae(target_img, output))
                SAM.update(Sam(target_img, output))
                COLOR_ANGLE.update(color_angle_loss_fn(output, target_img).item())

    print('--- Overall Metrics ---')
    print('PSNR: %f\n'
          'SSIM: %f\n'
          'SAM: %f\n'
          'MAE: %f\n'
          'ColorAngleLoss: %f' % (PSNR.avg, SSIM.avg, SAM.avg, MAE.avg, COLOR_ANGLE.avg))
    
    print('\n--- Per-Band Metrics ---')
    for c in range(num_bands):
        print(f'Band {c+1}: PSNR={psnr_per_band[c].avg:.4f}, SSIM={ssim_per_band[c].avg:.4f}, SAM={sam_per_band[c].avg:.4f}, MAE={mae_per_band[c].avg:.4f}, ColorAngle={color_angle_per_band[c].avg:.4f}')

    with open('metric.txt', 'a') as fd:
        fd.write(f'Weight: {os.path.basename(output_dir)}\n')
        fd.write('  Overall PSNR.avg:' + str(PSNR.avg) + 
             '  Overall SSIM.avg:' + str(SSIM.avg) + 
             '  Overall SAM.avg:' + str(SAM.avg) + 
             '  Overall MAE.avg:' + str(MAE.avg) + 
             '  Overall ColorAngleLoss.avg:' + str(COLOR_ANGLE.avg) + '\n')
        for c in range(num_bands):
            fd.write(f'  Band {c+1}: PSNR={psnr_per_band[c].avg:.4f}, SSIM={ssim_per_band[c].avg:.4f}, SAM={sam_per_band[c].avg:.4f}, MAE={mae_per_band[c].avg:.4f}, ColorAngle={color_angle_per_band[c].avg:.4f}\n')
        fd.write('\n')

if __name__ == '__main__':
    args = arg_parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_filelist = get_train_val_test_filelists(args.data_list_filepath)
    eval_data = SMILEDataset(args, test_filelist, data_split='test')
    eval_loader = DataLoader(dataset=eval_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    weight_path = 'backup_smile/OSFNet/weight_7.pth'  # 使用SMILE训练的权重
    print(f"\n正在评估权重文件: {weight_path}")

    # Create a specific output directory for this weight file
    weight_file_name = os.path.basename(weight_path)
    output_dir_for_weight = os.path.join(args.output_root_dir, os.path.splitext(weight_file_name)[0])

    network = osfnet().to(device)
    # Handle potential DataParallel prefix
    state_dict = torch.load(weight_path, map_location=device)
    if list(state_dict.keys())[0].startswith('module.'):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:] # remove `module.`
            new_state_dict[name] = v
        network.load_state_dict(new_state_dict)
    else:
        network.load_state_dict(state_dict)

    network.eval()
    for _, param in network.named_parameters():
        param.requires_grad = False
    eval(eval_loader, network, save_images=True, output_dir=output_dir_for_weight, device=device)