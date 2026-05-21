# -*- coding: utf-8 -*-
# import torch
# from torch.utils import data
# from thop import profile
# from tqdm import tqdm
# import hydra
# from omegaconf import DictConfig, OmegaConf
# from torch import nn, optim, rand
# import models
# import utils
# import utils.func
# import utils.mm_loader
# import utils.metric
# import torch.nn.functional as F
# import csv
# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '5'
# @hydra.main(version_base=None, config_path="./conf", config_name="config")
# def main(cfg : DictConfig) -> None:
#     print(OmegaConf.to_yaml(cfg))
#     print(cfg.model.use_model) 
    
#     #--------------------------------------------------------------------------------------------
#     utils.func.set_seed(cfg.model.training_settings.seed)

#     device = torch.device(cfg.model.training_settings.device if torch.cuda.is_available() else 'cpu')
#     print(torch.cuda.is_available())

#     #------------------------------------------------------------------------------------------- -
#     train_sets = utils.mm_loader.mm_dataset(cfg,phase ='train')
#     test_sets = utils.mm_loader.mm_dataset(cfg,phase ='test')

#     print("train : {} , test : {}".format(len(train_sets),len(test_sets)))
#     train_loader = data.DataLoader(
#         train_sets,
#         cfg.model.training_settings.train_batch_size, 
#         shuffle=False, 
#         drop_last=True,
#         num_workers=cfg.model.training_settings.num_workers
#     )
#     test_loader = data.DataLoader(
#         test_sets,
#         cfg.model.training_settings.test_batch_size, 
#         shuffle=False, 
#         drop_last=True,
#         num_workers=cfg.model.training_settings.num_workers
#     )
    

#     #--------------------------------------------------------------------------------------------
#     criterion = torch.nn.CrossEntropyLoss(
#         reduction = 'mean',
#         weight = torch.tensor(cfg.dataset.rate)
#     ).to(device)
#     print(" criterion has been successfully loaded")

#     #--------------------------------------------------------------------------------------------

#     # model = hydra.utils.instantiate(
#     #     cfg.model.use_model
#     # ).to(device)

#     # print(" model has been successfully loaded")
#     model=models.LSTM_NEW.MFT_Fusion(in_dim1=144, in_dim2=1, out_dim=15, input_shape1=(144,32,32),input_shape2=(1,32,32),embed_dim=7,patch_size=4,stride=1).to(device)
#     print(" model has been successfully loaded")

#     optimizer = hydra.utils.instantiate(
#         cfg.model.optimizer,
#         params = model.parameters()
#     )
#     print(" optimizer has been successfully loaded")

#     scheduler = hydra.utils.instantiate(
#         cfg.model.scheduler,
#         optimizer = optimizer
#     )
#     print(" scheduler has been successfully loaded")
#     #--------------------------------------------------------------------------------------------

#     input1 = torch.randn(1,cfg.dataset.hsi_channel , *cfg.dataset.img_size).to(device)
#     input2 = torch.randn(1,cfg.dataset.lidar_channel, *cfg.dataset.img_size).to(device)


#     flops,params=profile(model,inputs=(input1,input2))
#     print("flops: {:.3f} G , params: {:.3f} M ".format(flops/1e9,params/1e6))
#     torch.cuda.empty_cache()

#     #--------------------------------------------------------------------------------------------
    
#     #load pt-------------------
#     #model.load_state_dict(torch.load(arg.co_meta,weights_only=True),False)
#     md_path = "/home/wcy/CODE/tcsvt/code_main/result/vision/Houston2013/Houston2013_drawing.md"
#     os.makedirs(os.path.dirname(md_path), exist_ok=True)

    
#     with open(md_path, "w", encoding="utf-8") as f:
#         f.write("| Epoch | Train Loss | Test Loss | OA (%) | AA (%) | Kappa (%) |\n")
#         f.write("|-------|------------|-----------|--------|--------|-----------|\n")


#     for epoch in range(cfg.model.training_settings.epochs):
#             #------------------------------------------
#             model.train()
#             loop = tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
#             for batch_idx, (hsi, lidar , label , mask) in loop :
#                 hsi = hsi.to(device)
#                 lidar = lidar.to(device)
#                 label = (label).to(device)
#                 mask = mask.to(device)
#                 #print(f"the input shape is resprctively{hsi.shape,lidar.shape,label.shape,mask.shape}")
#                 #print("____________________")
#                 pred1,pred2,pred3= model(hsi , lidar)
#                 #print(f"the out put shape is resprctively{pred1.shape,pred2.shape,pred3.shape}")
#                 optimizer.zero_grad()
        
#                 pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#                 pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#                 pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
#                 label = label.view(label.shape[0], -1)
#                 mask = mask.view(mask.shape[0], -1)

#                 idx = torch.where(mask > 0)
#                 pred1 = pred1[idx[0], :, idx[1]]
#                 pred2 = pred2[idx[0], :, idx[1]]
#                 pred3 = pred3[idx[0], :, idx[1]]
#                 label = label[idx]
                
#                 loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)

#                 loss.backward()
#                 optimizer.step()
#                 loop.set_description('train')
#             scheduler.step()
#             train_loss = loss.item()

#             #------------------------------------------
#             model.eval()
#             with torch.no_grad():
#                 cm = 0
#                 test_loss = 0

#                 loop = tqdm(enumerate(test_loader),total =len(test_loader),leave=False)
#                 for batch_idx, (hsi , lidar, label , mask) in loop:
#                     hsi = hsi.to(device)
#                     lidar = lidar.to(device)
#                     label = (label).to(device)
#                     mask = mask.to(device)
#                     pred1,pred2,pred3= model(hsi , lidar)

#                     pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#                     pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#                     pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
#                     label = label.view(label.shape[0], -1)
#                     mask = mask.view(mask.shape[0], -1)

#                     idx = torch.where(mask > 0)
#                     pred1 = pred1[idx[0], :, idx[1]]
#                     pred2 = pred2[idx[0], :, idx[1]]
#                     pred3 = pred3[idx[0], :, idx[1]]
#                     label = label[idx]

#                     loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)
                
#                     test_loss += loss.item()

#                     pred3 = pred3.detach().argmax(dim=-1)
#                     cm += utils.metric.compute_confusion_matrix(pred3,label,cfg.dataset.num_classes)
#                     loop.set_description('eval')
            
#             oa,aa,k = utils.metric.calculate_metrics(cm)
#             torch.cuda.empty_cache()
#             test_loss = test_loss/(batch_idx+1)

#             if(epoch%1==0):
#                 print("[ epoch: {}  ,  train_loss: {:.4f}  ,  test_loss: {:.4f}  ".format(epoch,train_loss,test_loss), '//' ,
#                 " OA: {:.2f} %  ,  AA: {:.2f} %  ,  k: {:.2f} %  ]".format( oa*100,aa*100,k*100))
#             #check point
#             log_line = f"| {epoch} | {train_loss:.4f} | {test_loss:.4f} | {oa*100:.2f} | {aa*100:.2f} | {k*100:.2f} |\n"
#             with open(md_path, "a", encoding="utf-8") as f:
#                 f.write(log_line)
#             if isinstance(model,torch.nn.DataParallel):   
#                 torch.save(model.module.state_dict(),cfg.model.training_settings.checkpoint)
#             else :
#                 torch.save(model.state_dict(),cfg.model.training_settings.checkpoint)
#             if epoch == cfg.model.training_settings.early_stop:
#                 break

# #torch.save({
# #     'epoch': epoch,
# #     'model_dict': model.state_dict(),

# #     'optimizer': optimizer.state_dict(),
# # }, checkpoint_path)


# if __name__ == "__main__" :
#     main()


# import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
# import torch
# from torch.utils import data
# from thop import profile
# from tqdm import tqdm
# import hydra
# from omegaconf import DictConfig, OmegaConf
# from torch import nn, optim, rand
# import models
# import utils
# import utils.func
# import utils.mm_loader
# import utils.metric
# import torch.nn.functional as F
# import csv
# import os
# @hydra.main(version_base=None, config_path="./conf", config_name="config")
# def main(cfg : DictConfig) -> None:
#     print(OmegaConf.to_yaml(cfg))
#     print(cfg.model.use_model) 
    
#     #--------------------------------------------------------------------------------------------
#     utils.func.set_seed(cfg.model.training_settings.seed)

#     device = torch.device(cfg.model.training_settings.device if torch.cuda.is_available() else 'cpu')
#     print(torch.cuda.is_available())

#     #------------------------------------------------------------------------------------------- -
#     train_sets = utils.mm_loader.mm_dataset(cfg,phase ='train')
#     test_sets = utils.mm_loader.mm_dataset(cfg,phase ='test')

#     print("train : {} , test : {}".format(len(train_sets),len(test_sets)))
#     train_loader = data.DataLoader(
#         train_sets,
#         cfg.model.training_settings.train_batch_size, 
#         shuffle=False, 
#         drop_last=True,
#         num_workers=cfg.model.training_settings.num_workers
#     )
#     test_loader = data.DataLoader(
#         test_sets,
#         cfg.model.training_settings.test_batch_size, 
#         shuffle=False, 
#         drop_last=True,
#         num_workers=cfg.model.training_settings.num_workers
#     )
    

#     #--------------------------------------------------------------------------------------------
#     criterion = torch.nn.CrossEntropyLoss(
#         reduction = 'mean',
#         weight = torch.tensor(cfg.dataset.rate)
#     ).to(device)
#     print(" criterion has been successfully loaded")

#     #--------------------------------------------------------------------------------------------

#     model = hydra.utils.instantiate(
#         cfg.model.use_model
#     ).to(device)

#     print(" model has been successfully loaded")
#     # model=models.LSTM_NEW.MFT_Fusion(in_dim1=144, in_dim2=1, out_dim=15, input_shape1=(144,32,32),input_shape2=(1,32,32)).to(device)
#     # print(" model has been successfully loaded")

#     optimizer = hydra.utils.instantiate(
#         cfg.model.optimizer,
#         params = model.parameters()
#     )
#     print(" optimizer has been successfully loaded")

#     scheduler = hydra.utils.instantiate(
#         cfg.model.scheduler,
#         optimizer = optimizer
#     )
#     print(" scheduler has been successfully loaded")
#     #--------------------------------------------------------------------------------------------

#     input1 = torch.randn(1,cfg.dataset.hsi_channel , *cfg.dataset.img_size).to(device)
#     input2 = torch.randn(1,cfg.dataset.lidar_channel, *cfg.dataset.img_size).to(device)


#     # flops,params=profile(model,inputs=(input1,input2))
#     # print("flops: {:.3f} G , params: {:.3f} M ".format(flops/1e9,params/1e6))
#     # torch.cuda.empty_cache()

#     #--------------------------------------------------------------------------------------------
    
#     #load pt-------------------
#     #model.load_state_dict(torch.load(arg.co_meta,weights_only=True),False)
#     md_path = "/home/wcy/CODE/tcsvt/code_main/result/markdown_result/Houston2013_detailed.md"
#     os.makedirs(os.path.dirname(md_path), exist_ok=True)

    
#     with open(md_path, "w", encoding="utf-8") as f:
#         f.write("| Epoch | Train Loss | Test Loss | OA (%) | AA (%) | Kappa (%) |\n")
#         f.write("|-------|------------|-----------|--------|--------|-----------|\n")


#     best_OA = 0.0
#     best_AA = 0.0
#     best_Kappa = 0.0

#     # 开始训练循环
#     for epoch in range(cfg.model.training_settings.epochs):
#             # ------------------------------------------
#             # 训练阶段
#             # ------------------------------------------
#             model.train()
#             loop = tqdm(enumerate(train_loader), total=len(train_loader), leave=False)
            
#             for batch_idx, (hsi, lidar, label, mask) in loop:
#                 hsi = hsi.to(device)
#                 lidar = lidar.to(device)
#                 label = label.to(device)
#                 mask = mask.to(device)

#                 pred1, pred2, pred3 = model(hsi, lidar)
                
#                 optimizer.zero_grad()
        
#                 pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#                 pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#                 pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
                
#                 label = label.view(label.shape[0], -1)
#                 mask = mask.view(mask.shape[0], -1)

#                 # 使用 Mask 筛选有效像素
#                 idx = torch.where(mask > 0)
#                 pred1 = pred1[idx[0], :, idx[1]]
#                 pred2 = pred2[idx[0], :, idx[1]]
#                 pred3 = pred3[idx[0], :, idx[1]]
#                 label = label[idx]
                
#                 # [防报错] 确保 label 是 1D 的 Long 类型
#                 if label.dim() > 1:
#                     label = label.squeeze()
#                 label = label.long()

#                 loss = criterion(pred3, label) + F.mse_loss(pred1, pred3) + F.mse_loss(pred2, pred3)

#                 loss.backward()
#                 optimizer.step()
#                 loop.set_description('train')
            
#             scheduler.step()
#             train_loss = loss.item()

#             # ------------------------------------------
#             # 验证阶段
#             # ------------------------------------------
#             model.eval()
#             with torch.no_grad():
#                 cm = 0
#                 test_loss = 0

#                 loop = tqdm(enumerate(test_loader), total=len(test_loader), leave=False)
                
#                 for batch_idx, (hsi, lidar, label, mask) in loop:
#                     hsi = hsi.to(device)
#                     lidar = lidar.to(device)
#                     label = label.to(device)
#                     mask = mask.to(device)
                    
#                     pred1, pred2, pred3 = model(hsi, lidar)

#                     pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#                     pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#                     pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
#                     label = label.view(label.shape[0], -1)
#                     mask = mask.view(mask.shape[0], -1)

#                     idx = torch.where(mask > 0)
#                     pred1 = pred1[idx[0], :, idx[1]]
#                     pred2 = pred2[idx[0], :, idx[1]]
#                     pred3 = pred3[idx[0], :, idx[1]]
#                     label = label[idx]
                    
#                     # [防报错] 验证集同样确保 label 格式正确
#                     if label.dim() > 1:
#                         label = label.squeeze()
#                     label = label.long()

#                     loss = criterion(pred3, label) + F.mse_loss(pred1, pred3) + F.mse_loss(pred2, pred3)
                
#                     test_loss += loss.item()

#                     pred3 = pred3.detach().argmax(dim=-1)
#                     cm += utils.metric.compute_confusion_matrix(pred3, label, cfg.dataset.num_classes)
#                     loop.set_description('eval')
            
#             # 计算当轮指标
#             oa, aa, k = utils.metric.calculate_metrics(cm)
#             torch.cuda.empty_cache()
#             test_loss = test_loss / (batch_idx + 1)

#             # [关键修改] 更新历史最优指标 (OA, AA, Kappa)
#             if oa > best_OA: best_OA = oa
#             if aa > best_AA: best_AA = aa
#             if k > best_Kappa: best_Kappa = k

#             if epoch % 1 == 0:
#                 print("[ epoch: {} , train_loss: {:.4f} , test_loss: {:.4f} ".format(epoch, train_loss, test_loss), '//',
#                       " OA: {:.2f} % , AA: {:.2f} % , k: {:.2f} % ]".format(oa * 100, aa * 100, k * 100))
#                 # 打印当前已知的最佳结果
#                 print(f"Current Best -> OA: {best_OA*100:.2f}%, AA: {best_AA*100:.2f}%, Kappa: {best_Kappa*100:.2f}%")

#             # 写入过程日志
#             log_line = f"| {epoch} | {train_loss:.4f} | {test_loss:.4f} | {oa*100:.2f} | {aa*100:.2f} | {k*100:.2f} |\n"
#             with open(md_path, "a", encoding="utf-8") as f:
#                 f.write(log_line)
            
#             # 保存权重
#             if isinstance(model, torch.nn.DataParallel):
#                 torch.save(model.module.state_dict(), cfg.model.training_settings.checkpoint)
#             else:
#                 torch.save(model.state_dict(), cfg.model.training_settings.checkpoint)
                
#             if epoch == cfg.model.training_settings.early_stop:
#                 break

#     # [新增] 训练循环结束后，写入最终的“三项最佳”汇总
#     print("\n================ FINAL BEST RESULTS ================")
#     print(f"Best OA: {best_OA*100:.2f}%")
#     print(f"Best AA: {best_AA*100:.2f}%")
#     print(f"Best Kappa: {best_Kappa*100:.2f}%")
    
#     with open(md_path, "a", encoding="utf-8") as f:
#         f.write("\n\n### Best Performance Summary (Peak Values)\n")
#         f.write("| Metric | Best Value (%) |\n")
#         f.write("|---|---|\n")
#         f.write(f"| Best OA | {best_OA*100:.2f} |\n")
#         f.write(f"| Best AA | {best_AA*100:.2f} |\n")
#         f.write(f"| Best Kappa | {best_Kappa*100:.2f} |\n")

#     print("====================================================")
#     # for epoch in range(cfg.model.training_settings.epochs):
#     #         #------------------------------------------
#     #         model.train()
#     #         loop = tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
#     #         for batch_idx, (hsi, lidar , label , mask) in loop :
#     #             hsi = hsi.to(device)
#     #             lidar = lidar.to(device)
#     #             label = (label).to(device)
#     #             mask = mask.to(device)
#     #             #print(f"the input shape is resprctively{hsi.shape,lidar.shape,label.shape,mask.shape}")
#     #             #print("____________________")
#     #             pred1,pred2,pred3= model(hsi , lidar)
#     #             #print(f"the out put shape is resprctively{pred1.shape,pred2.shape,pred3.shape}")
#     #             optimizer.zero_grad()
        
#     #             pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#     #             pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#     #             pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
#     #             label = label.view(label.shape[0], -1)
#     #             mask = mask.view(mask.shape[0], -1)

#     #             idx = torch.where(mask > 0)
#     #             pred1 = pred1[idx[0], :, idx[1]]
#     #             pred2 = pred2[idx[0], :, idx[1]]
#     #             pred3 = pred3[idx[0], :, idx[1]]
#     #             label = label[idx]
                
#     #             loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)

#     #             loss.backward()
#     #             optimizer.step()
#     #             loop.set_description('train')
#     #         scheduler.step()
#     #         train_loss = loss.item()

#     #         #------------------------------------------
#     #         model.eval()
#     #         with torch.no_grad():
#     #             cm = 0
#     #             test_loss = 0

#     #             loop = tqdm(enumerate(test_loader),total =len(test_loader),leave=False)
#     #             for batch_idx, (hsi , lidar, label , mask) in loop:
#     #                 hsi = hsi.to(device)
#     #                 lidar = lidar.to(device)
#     #                 label = (label).to(device)
#     #                 mask = mask.to(device)
#     #                 pred1,pred2,pred3= model(hsi , lidar)

#     #                 pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
#     #                 pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
#     #                 pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
#     #                 label = label.view(label.shape[0], -1)
#     #                 mask = mask.view(mask.shape[0], -1)

#     #                 idx = torch.where(mask > 0)
#     #                 pred1 = pred1[idx[0], :, idx[1]]
#     #                 pred2 = pred2[idx[0], :, idx[1]]
#     #                 pred3 = pred3[idx[0], :, idx[1]]
#     #                 label = label[idx]

#     #                 loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)
                
#     #                 test_loss += loss.item()

#     #                 pred3 = pred3.detach().argmax(dim=-1)
#     #                 cm += utils.metric.compute_confusion_matrix(pred3,label,cfg.dataset.num_classes)
#     #                 loop.set_description('eval')
            
#     #         oa,aa,k = utils.metric.calculate_metrics(cm)
#     #         torch.cuda.empty_cache()

#     #         test_loss = test_loss/(batch_idx+1)

#     #         if(epoch%10==0):
#     #             print("[ epoch: {}  ,  train_loss: {:.4f}  ,  test_loss: {:.4f}  ".format(epoch,train_loss,test_loss), '//' ,
#     #             " OA: {:.2f} %  ,  AA: {:.2f} %  ,  k: {:.2f} %  ]".format( oa*100,aa*100,k*100))
#     #         #check point
#     #         log_line = f"| {epoch} | {train_loss:.4f} | {test_loss:.4f} | {oa*100:.2f} | {aa*100:.2f} | {k*100:.2f} |\n"
#     #         with open(md_path, "a", encoding="utf-8") as f:
#     #             f.write(log_line)
#     #         if isinstance(model,torch.nn.DataParallel):
#     #             torch.save(model.module.state_dict(),cfg.model.training_settings.checkpoint)
#     #         else :
#     #             torch.save(model.state_dict(),cfg.model.training_settings.checkpoint)
#     #         if epoch == cfg.model.training_settings.early_stop:
#     #             break

# #torch.save({
# #     'epoch': epoch,
# #     'model_dict': model.state_dict(),
# #     'optimizer': optimizer.state_dict(),
# # }, checkpoint_path)


# if __name__ == "__main__" :
#     main()
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1" 
import torch
from torch.utils import data
from thop import profile
from tqdm import tqdm
import hydra
from omegaconf import DictConfig, OmegaConf
from torch import nn, optim, rand
import models
import utils
import utils.func
import utils.mm_loader
import utils.metric
import torch.nn.functional as F
import csv

import numpy as np # 确保导入numpy

@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main(cfg : DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    print(cfg.model.use_model) 
    
    #--------------------------------------------------------------------------------------------
    utils.func.set_seed(cfg.model.training_settings.seed)

    device = torch.device(cfg.model.training_settings.device if torch.cuda.is_available() else 'cpu')
    print(torch.cuda.is_available())

    #------------------------------------------------------------------------------------------- -
    train_sets = utils.mm_loader.mm_dataset(cfg,phase ='train')
    test_sets = utils.mm_loader.mm_dataset(cfg,phase ='test')

    print("train : {} , test : {}".format(len(train_sets),len(test_sets)))
    train_loader = data.DataLoader(
        train_sets,
        cfg.model.training_settings.train_batch_size, 
        shuffle=False, 
        drop_last=True,
        num_workers=cfg.model.training_settings.num_workers
    )
    test_loader = data.DataLoader(
        test_sets,
        cfg.model.training_settings.test_batch_size, 
        shuffle=False, 
        drop_last=True,
        num_workers=cfg.model.training_settings.num_workers
    )
    

    #--------------------------------------------------------------------------------------------
    criterion = torch.nn.CrossEntropyLoss(
        reduction = 'mean',
        weight = torch.tensor(cfg.dataset.rate)
    ).to(device)
    print(" criterion has been successfully loaded")

    #--------------------------------------------------------------------------------------------

    model = hydra.utils.instantiate(
        cfg.model.use_model
    ).to(device)

    print(" model has been successfully loaded")

    optimizer = hydra.utils.instantiate(
        cfg.model.optimizer,
        params = model.parameters()
    )
    print(" optimizer has been successfully loaded")

    scheduler = hydra.utils.instantiate(
        cfg.model.scheduler,
        optimizer = optimizer
    )
    print(" scheduler has been successfully loaded")
    #--------------------------------------------------------------------------------------------

    # input1 = torch.randn(1,cfg.dataset.hsi_channel , *cfg.dataset.img_size).to(device)
    # input2 = torch.randn(1,cfg.dataset.lidar_channel, *cfg.dataset.img_size).to(device)
    # flops,params=profile(model,inputs=(input1,input2))
    # print("flops: {:.3f} G , params: {:.3f} M ".format(flops/1e9,params/1e6))
    # torch.cuda.empty_cache()

    #--------------------------------------------------------------------------------------------
    
    md_path = "/home/wcy/CODE/tcsvt/code_main/result/markdown_result/Augsburg_detailed.md"
    os.makedirs(os.path.dirname(md_path), exist_ok=True)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("| Epoch | Train Loss | Test Loss | OA (%) | AA (%) | Kappa (%) |\n")
        f.write("|-------|------------|-----------|--------|--------|-----------|\n")

    # [新增] 初始化记录历史最优指标的变量
    best_OA = 0.0
    best_AA = 0.0
    best_Kappa = 0.0
    # 初始化记录每一个地类历史最高精度的 Tensor
    best_class_accs = torch.zeros(cfg.dataset.num_classes).to(device)

    for epoch in range(cfg.model.training_settings.epochs):
            #------------------------------------------
            model.train()
            loop = tqdm(enumerate(train_loader),total = len(train_loader),leave=False)
            
            # 用于记录训练集的loss
            epoch_train_loss = 0.0
            
            for batch_idx, (hsi, lidar , label , mask) in loop :
                hsi = hsi.to(device)
                lidar = lidar.to(device)
                label = (label).to(device)
                mask = mask.to(device)
             
                pred1,pred2,pred3= model(hsi , lidar)
                optimizer.zero_grad()
        
                pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
                pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
                pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
                label = label.view(label.shape[0], -1)
                mask = mask.view(mask.shape[0], -1)

                idx = torch.where(mask > 0)
                pred1 = pred1[idx[0], :, idx[1]]
                pred2 = pred2[idx[0], :, idx[1]]
                pred3 = pred3[idx[0], :, idx[1]]
                label = label[idx]
                
                loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)

                loss.backward()
                optimizer.step()
                loop.set_description(f'Epoch [{epoch}/{cfg.model.training_settings.epochs}] Train')
                
                # 累加loss用于显示
                epoch_train_loss = loss.item()

            scheduler.step()
            train_loss = epoch_train_loss

            #------------------------------------------
            model.eval()
            with torch.no_grad():
                cm = 0
                test_loss = 0

                loop = tqdm(enumerate(test_loader),total =len(test_loader),leave=False)
                for batch_idx, (hsi , lidar, label , mask) in loop:
                    hsi = hsi.to(device)
                    lidar = lidar.to(device)
                    label = (label).to(device)
                    mask = mask.to(device)
                    pred1,pred2,pred3= model(hsi , lidar)

                    pred1 = pred1.view(pred1.shape[0], cfg.dataset.num_classes, -1)
                    pred2 = pred2.view(pred2.shape[0], cfg.dataset.num_classes, -1)
                    pred3 = pred3.view(pred3.shape[0], cfg.dataset.num_classes, -1)
                    label = label.view(label.shape[0], -1)
                    mask = mask.view(mask.shape[0], -1)

                    idx = torch.where(mask > 0)
                    pred1 = pred1[idx[0], :, idx[1]]
                    pred2 = pred2[idx[0], :, idx[1]]
                    pred3 = pred3[idx[0], :, idx[1]]
                    label = label[idx]

                    loss = criterion(pred3, label) +F.mse_loss(pred1,pred3)+F.mse_loss(pred2,pred3)
                
                    test_loss += loss.item()

                    pred3 = pred3.detach().argmax(dim=-1)
                    cm += utils.metric.compute_confusion_matrix(pred3,label,cfg.dataset.num_classes)
                    loop.set_description('eval')
            
            # 计算 OA, AA, Kappa
            oa, aa, k = utils.metric.calculate_metrics(cm)
            
            # [新增] 计算每类精度并更新最优值
            # 确保 cm 是 tensor 并在 GPU 上以便于计算
            if isinstance(cm, np.ndarray):
                cm_tensor = torch.from_numpy(cm).to(device)
            else:
                cm_tensor = torch.tensor(cm).to(device)

            # 避免除以0
            row_sum = cm_tensor.sum(axis=1)
            row_sum[row_sum == 0] = 1 
            per_class_acc = torch.diag(cm_tensor) / row_sum
            
            # 更新历史最优值
            best_class_accs = torch.max(best_class_accs, per_class_acc)
            if oa > best_OA: best_OA = oa
            if aa > best_AA: best_AA = aa
            if k > best_Kappa: best_Kappa = k

            torch.cuda.empty_cache()
            test_loss = test_loss/(batch_idx+1)

            # 输出日志
            if(epoch % 1 == 0): # 修改为每个epoch都打印，或者保持 % 10
                print(f"\n-------- Epoch {epoch} Results --------")
                # 打印每一类的精度
                for i, acc in enumerate(per_class_acc):
                    print("Class {0:2d} Acc: {1:.4f} (Best: {2:.4f})".format(
                        i + 1, acc.item(), best_class_accs[i].item()))
                
                print("[ epoch: {}  ,  train_loss: {:.4f}  ,  test_loss: {:.4f}  ".format(epoch,train_loss,test_loss), '//' ,
                " OA: {:.2f} % (Best: {:.2f}) ,  AA: {:.2f} % (Best: {:.2f}) ,  k: {:.2f} % (Best: {:.2f}) ]".format( 
                    oa*100, best_OA*100, aa*100, best_AA*100, k*100, best_Kappa*100))

            # 写入 Markdown
            log_line = f"| {epoch} | {train_loss:.4f} | {test_loss:.4f} | {oa*100:.2f} | {aa*100:.2f} | {k*100:.2f} |\n"
            with open(md_path, "a", encoding="utf-8") as f:
                f.write(log_line)
            
            # 保存权重
            if isinstance(model,torch.nn.DataParallel):
                torch.save(model.module.state_dict(),cfg.model.training_settings.checkpoint)
            else :
                torch.save(model.state_dict(),cfg.model.training_settings.checkpoint)
        
            if epoch == cfg.model.training_settings.early_stop:
                break

    # [新增] 训练结束后，在 Markdown 结尾追加最终统计
    print("\n================ FINAL BEST RESULTS ================")
    with open(md_path, "a", encoding="utf-8") as f:
        f.write("\n\n### Best Performance Summary (Peak Values across all Epochs)\n")
        f.write("| Metric | Best Value (%) |\n")
        f.write("|---|---|\n")
        f.write(f"| Best OA | {best_OA*100:.2f} |\n")
        f.write(f"| Best AA | {best_AA*100:.2f} |\n")
        f.write(f"| Best Kappa | {best_Kappa*100:.2f} |\n\n")
        
        f.write("#### Best Accuracy per Class\n")
        f.write("| Class ID | Best Accuracy (%) |\n")
        f.write("|---|---|\n")
        
        print(f"Best OA: {best_OA*100:.2f}%, Best AA: {best_AA*100:.2f}%, Best Kappa: {best_Kappa*100:.2f}%")
        for i, acc in enumerate(best_class_accs):
            print(f"Class {i+1} Best: {acc*100:.2f}%")
            f.write(f"| {i+1} | {acc*100:.2f} |\n")
    print("====================================================")


if __name__ == "__main__" :
    main()
    
    
    