###适用于SMILE-CR数据集的训练脚本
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

torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
from torch.utils.data import DataLoader
from model.smile_osfnet_ReARConv_FA_noASPP import osfnet
from loss_colorloss_smile import sl1_ssim_sam_loss
from dataloader_smile import SMILEDataset, get_train_val_test_filelists
from utils.common import AverageMeter
from utils.metric import Psnr, Ssim, Sam, Mae
from tqdm import tqdm
import argparse
import warnings
import rasterio
from loss import ColorAngleLoss

import torch
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())

import sys
from log import Logger
sys.stdout = Logger("log", sys.stdout)
sys.stderr = Logger("log", sys.stderr)

def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_workers', default=6, type=int)
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--backup_dir', default='./backup_smile/osfnet', type=str)
    parser.add_argument('--star_epoch', default=0, type=int)
    parser.add_argument('--total_epoch', default=30, type=int)
    parser.add_argument('--checkpoint_interval', default=1, type=int)
    parser.add_argument('--weight_path', default=None, type=str)
    parser.add_argument('--load_size', type=int, default=512)
    parser.add_argument('--input_data_folder', type=str, default='SMILE-CR')
    parser.add_argument('--train_data_list_filepath', type=str, default='SMILE-CR/train/train_data.csv')
    parser.add_argument('--val_data_list_filepath', type=str, default='SMILE-CR/val/val_data.csv')
    parser.add_argument('--test_data_list_filepath', type=str, default='SMILE-CR/test/test_data.csv')
    parser.add_argument('--is_test', type=bool, default=False)
    args = parser.parse_args()
    return args

def train(train_loader, network, criterion, optimizer, epoch_idx, device):
    losses = AverageMeter()
    torch.cuda.empty_cache()
    network.train()

    idx_iter = 0
    for batch in train_loader:
        try:
            cloudy_img = batch['cloudy_data'].to(device)
            s1_img = batch['s1_data'].to(device)
            target_img = batch['target'].to(device)
            output = network(cloudy_img, s1_img)
            loss = criterion(output, target_img)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            losses.update(loss.item())
            idx_iter += 1
            print('epoch: {} Iter: {} Loss: {} avg: {:.6f}'.format(epoch_idx, idx_iter, loss.item(), losses.avg))
        except Exception as e:
            print(f"Warning: 跳过当前batch，原因：{e}")
            continue
    fd = open('loss.txt', 'a')
    fd.write(str(epoch_idx) + ': ' + str(losses.avg) + '\n')
    fd.close()

def eval(eval_loader, network, save_images=False, output_dir=None, device=None):
    network.eval()
    PSNR = AverageMeter()
    SSIM = AverageMeter()
    SAM = AverageMeter()
    MAE = AverageMeter()
    COLOR_ANGLE = AverageMeter()
    color_angle_loss_fn = ColorAngleLoss().to(device)
    
    if save_images and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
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
                            
            PSNR.update(Psnr(target_img, output))
            SSIM.update(Ssim(target_img, output))
            MAE.update(Mae(target_img, output))
            SAM.update(Sam(target_img, output))
            COLOR_ANGLE.update(color_angle_loss_fn(output, target_img).item())
            
    print('PSNR: %f\n'
          'SSIM: %f\n'
          'SAM: %f\n'
          'MAE: %f\n'
          'ColorAngleLoss: %f' % (PSNR.avg, SSIM.avg, SAM.avg, MAE.avg, COLOR_ANGLE.avg))
    
    with open('metric.txt', 'a') as fd:
        fd.write('  PSNR.avg:' + str(PSNR.avg) + 
             '  SSIM.avg:' + str(SSIM.avg) + 
             '  SAM.avg:' + str(SAM.avg) + 
             '  MAE.avg:' + str(MAE.avg) + 
             '  ColorAngleLoss.avg:' + str(COLOR_ANGLE.avg) + '\n')
    
    return PSNR.avg, SSIM.avg, SAM.avg, MAE.avg, COLOR_ANGLE.avg

if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=UserWarning)
    args = arg_parse()
    
    # 强制设置GPU - 确保使用6、7号GPU
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    
    # 重新初始化CUDA上下文
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        device = torch.device("cuda:0")  # 现在的cuda:0对应物理GPU 6
        print(f"Using device: {device}")
        print(f"Available GPUs: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device("cpu")

    # 创建网络模型
    network = osfnet()
    
    # 加载预训练权重（如果有）
    if args.weight_path is not None:
        print(f"Loading weights from {args.weight_path}")
        state_dict = torch.load(args.weight_path, map_location='cpu')
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        is_dataparallel_checkpoint = any(['module.' in k for k in state_dict.keys()])
        if is_dataparallel_checkpoint:
            print("Checkpoint was saved with DataParallel, removing 'module.' prefix.")
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k
                new_state_dict[name] = v
            network.load_state_dict(new_state_dict)
        else:
            network.load_state_dict(state_dict)
    
    # 设置多GPU
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            network = nn.DataParallel(network)
            print(f"Using {torch.cuda.device_count()} GPUs (物理GPU 6,7)")
        else:
            print("Using single GPU (物理GPU 6)")
    
    network.to(device)

    # 设置损失函数和优化器
    criterion = sl1_ssim_sam_loss().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)

    # 获取文件列表
    train_filelist, _, _ = get_train_val_test_filelists(args.train_data_list_filepath)
    _, val_filelist, _ = get_train_val_test_filelists(args.val_data_list_filepath)
    _, _, test_filelist = get_train_val_test_filelists(args.test_data_list_filepath)
    
    print(f"Train dataset size: {len(train_filelist)}")
    print(f"Val dataset size: {len(val_filelist)}")
    print(f"Test dataset size: {len(test_filelist)}")

    # 训练循环
    for epoch_idx in range(args.star_epoch, args.star_epoch + args.total_epoch):
        print(f"\n=== Epoch {epoch_idx+1}/{args.star_epoch + args.total_epoch} ===")
        
        # 更新epoch
        if hasattr(network, 'module'):
            if hasattr(network.module, 'update_epoch'):
                network.module.update_epoch(epoch_idx)
        else:
            if hasattr(network, 'update_epoch'):
                network.update_epoch(epoch_idx)
        
        # 创建训练数据集和加载器
        train_data = SMILEDataset(args, train_filelist, data_split='train')
        train_loader = DataLoader(
            dataset=train_data, 
            batch_size=args.batch_size, 
            shuffle=True,
            num_workers=args.num_workers, 
            pin_memory=True, 
            drop_last=True
        )
        
        # 训练
        print(f"Training epoch {epoch_idx+1}...")
        train(train_loader, network, criterion, optimizer, epoch_idx, device)
        scheduler.step()
        
        # 保存模型
        os.makedirs(args.backup_dir, exist_ok=True)
        weight_path = os.path.join(args.backup_dir, f"weight_{epoch_idx+1}.pth")
        if hasattr(network, 'module'):
            torch.save(network.module.state_dict(), weight_path)
        else:
            torch.save(network.state_dict(), weight_path)
        print(f"Saved model weights to {weight_path}")

        # 验证（每个epoch后）
        print(f"\nValidation after epoch {epoch_idx+1}:")
        val_data = SMILEDataset(args, val_filelist, data_split='val')
        val_loader = DataLoader(
            dataset=val_data, 
            batch_size=1, 
            shuffle=False, 
            num_workers=args.num_workers
        )
        val_metrics = eval(val_loader, network, save_images=False, device=device)
        
        # 测试（每个epoch后）
        print(f"\nTest after epoch {epoch_idx+1}:")
        test_data = SMILEDataset(args, test_filelist, data_split='test')
        test_loader = DataLoader(
            dataset=test_data, 
            batch_size=1, 
            shuffle=False, 
            num_workers=args.num_workers
        )
        test_metrics = eval(test_loader, network, save_images=False, device=device)
        
    # 最终测试（保存图像）
    print("\n=== Final evaluation on test set ===")
    test_data = SMILEDataset(args, test_filelist, data_split='test')
    test_loader = DataLoader(
        dataset=test_data, 
        batch_size=1, 
        shuffle=False, 
        num_workers=args.num_workers
    )
    final_metrics = eval(test_loader, network, save_images=True, output_dir='./output_osfnet_smile', device=device)
    print("Training completed!")
