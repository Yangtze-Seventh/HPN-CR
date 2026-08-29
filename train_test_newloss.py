###在每一轮epoch后面增加一个输出指标
import os
import torch
torch.autograd.set_detect_anomaly(True)#在反向传播过程中，当第一次遇到不正确的梯度（如 NaN 或 Inf）时，提供更详细的 Python 调用栈，帮助定位到具体是哪个操作最先产生了问题
import torch.nn as nn
from torch.utils.data import DataLoader
from model.osfnet_ReARConv_FA_noASPP import osfnet_rgb # 请确保 osfnet_sf_MDAF.py 中的 osfnet 模型定义兼容多卡或不需要特殊处理
from newloss import sl1_ssim_sam_loss
from newloss import LossScheduler
from dataloader import AlignedDataset, get_train_val_test_filelists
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
    parser.add_argument('--num_workers', default=6, type=int)#原为6
    parser.add_argument('--lr', default=5e-5, type=float)
    parser.add_argument('--batch_size', default=32, type=int)#改为16  原为32
    parser.add_argument('--backup_dir', default='./backup/osfnet_ReARConv_FA_noASPP_RGB', type=str)
    parser.add_argument('--star_epoch', default=0, type=int)
    parser.add_argument('--total_epoch', default=15, type=int)
    parser.add_argument('--checkpoint_interval', default=1, type=int)
    parser.add_argument('--weight_path', default=None, type=str)
    # parser.add_argument('--cuda_num', default='0', type=str) # 此参数不再直接用于设置CUDA_VISIBLE_DEVICES，将通过代码自动检测或手动设置多卡
    parser.add_argument('--load_size', type=int, default=256)
    parser.add_argument('--input_data_folder', type=str, default='./SEN12MS-CR/train/')
    parser.add_argument('--data_list_filepath', type=str, default='./SEN12MS-CR/train/data.csv')
    parser.add_argument('--test_data_list_filepath', type=str, default='./SEN12MS-CR/test/data.csv')
    parser.add_argument('--is_test', type=bool, default=False)
    parser.add_argument('--use_rgb', dest='use_rgb', action='store_true')
    parser.add_argument('--no_use_rgb', dest='use_rgb', action='store_false')
    parser.set_defaults(use_rgb=True)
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
    color_angle_loss_fn = ColorAngleLoss().to(device)  # 实例化损失并移动到设备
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
                    with rasterio.open(
                        tif_path, 'w', driver='GTiff', height=H, width=W, count=ms_output.shape[0], dtype=ms_output.dtype
                    ) as dst:
                        for band in range(ms_output.shape[0]):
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

if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=UserWarning)
    args = arg_parse()
    
    # 设置使用的GPU，例如 '0,1,2,3'。如果只想用特定的卡，比如卡3，就设置为 '3'
    # 如果不设置，PyTorch默认使用所有可见的GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = '0,1' # 取消注释并根据需要修改

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network = osfnet_rgb() if args.use_rgb else osfnet()
    
    if args.weight_path is not None:
        print(f"Loading weights from {args.weight_path}")
        # 加载权重时，需要考虑权重是单卡保存还是多卡(DataParallel)保存的
        state_dict = torch.load(args.weight_path, map_location='cpu') # 先加载到CPU
        # 如果权重是用DataParallel保存的，键名会包含'module.'前缀
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        is_dataparallel_checkpoint = any(['module.' in k for k in state_dict.keys()])
        if is_dataparallel_checkpoint:
            print("Checkpoint was saved with DataParallel, removing 'module.' prefix.")
            for k, v in state_dict.items():
                name = k[7:] if k.startswith('module.') else k # 移除 'module.'
                new_state_dict[name] = v
            network.load_state_dict(new_state_dict)
        else:
            network.load_state_dict(state_dict)
    
    # 检查可用的GPU数量，并使用DataParallel包装模型
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            #print(f"Let's use {torch.cuda.device_count()} GPUs!")
            network = nn.DataParallel(network) # 包装模型以支持多GPU
        #else:
            #print("Using a single GPU.")
    #else:
        #print("CUDA is not available, using CPU.")

    network.to(device) # 将模型（或DataParallel包装后的模型）移动到目标设备

    criterion = sl1_ssim_sam_loss(weights={'l1': 0.2, 'ssim': 0.8, 'sam': 0.005, 'color': 0.0}).to(device)
    if args.use_rgb:
        try:
            import pytorch_msssim
            if hasattr(criterion, 'ssim_loss'):
                criterion.ssim_loss = pytorch_msssim.MS_SSIM(data_range=1, channel=3).to(device)
        except Exception as e:
            print(f"Warning: RGB模式下重设MS-SSIM通道失败：{e}")
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.8)
    loss_scheduler = LossScheduler(strategy='three_phase')

    train_filelist, _, _ = get_train_val_test_filelists(args.data_list_filepath)
    _, _, test_filelist = get_train_val_test_filelists(args.test_data_list_filepath)
    train_data_folder = args.input_data_folder
    test_data_folder = './SEN12MS-CR/test/'

    for epoch_idx in range(args.star_epoch, args.star_epoch + args.total_epoch):
        # 如果模型被DataParallel包装，访问原始模型的方法需要通过 .module
        weights = loss_scheduler.get_weights(epoch_idx)
        criterion.set_weights(weights)
        # 检查网络是否被DataParallel包装
        if hasattr(network, 'module'):
            network.module.update_epoch(epoch_idx)
        else:
            network.update_epoch(epoch_idx)
        
        args.input_data_folder = train_data_folder
        train_data = AlignedDataset(args, train_filelist)
        train_loader = DataLoader(dataset=train_data, batch_size=args.batch_size, shuffle=True,
                                  num_workers=args.num_workers, pin_memory=True, drop_last=True)
        train(train_loader, network, criterion, optimizer, epoch_idx, device)
        scheduler.step()
        
        os.makedirs(args.backup_dir, exist_ok=True)
        weight_path = os.path.join(args.backup_dir, f"weight_{epoch_idx+1}.pth")
        # 保存模型时，如果使用了DataParallel，建议保存 network.module.state_dict()
        if hasattr(network, 'module'):
            torch.save(network.module.state_dict(), weight_path)
        else:
            torch.save(network.state_dict(), weight_path)
        print(f"Saved model weights to {weight_path}")

        args.input_data_folder = test_data_folder
        test_data = AlignedDataset(args, test_filelist)
        test_loader = DataLoader(dataset=test_data, batch_size=1, shuffle=False, num_workers=args.num_workers)
        eval(test_loader, network, save_images=False, device=device)
        
    args.input_data_folder = test_data_folder
    test_data = AlignedDataset(args, test_filelist)
    test_loader = DataLoader(dataset=test_data, batch_size=1, shuffle=False, num_workers=args.num_workers)
    eval(test_loader, network, save_images=False, device=device)

