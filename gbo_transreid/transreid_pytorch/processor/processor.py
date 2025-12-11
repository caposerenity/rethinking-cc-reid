import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
from torch.cuda import amp
import torch.distributed as dist
import numpy as np
import copy
from .min_norm_solvers import MinNormSolver, gradient_normalizers
from torch.utils.tensorboard import SummaryWriter
from pytorch_grad_cam import GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, FullGrad
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2
import torchvision.transforms as T

def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             train_loader_cc,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fns,
             num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS
    writer = SummaryWriter('/dockerdata/path/log/transreid/tensorboard/sgd')
    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            logger.info('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=True)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    weight_meter = AverageMeter()
    weight_meter_cc = AverageMeter()

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    # train
    iter = 0
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        weight_meter.reset()
        weight_meter_cc.reset()
        evaluator.reset()
        model.train()
        #for n_iter, (img, vid, target_cam, target_view, cloth_ids) in enumerate(train_loader):
        for n_iter, ((img, vid, target_cam, target_view, cloth_ids), (img_cc, vid_cc, target_cam_cc, target_view_cc, cloth_ids_cc)) in enumerate(zip(train_loader, train_loader_cc)):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            # upper clothes sampling
            '''upper=(seg==np.array([128,0,128])) #(512, 256, 128, 3)
            upper= np.expand_dims(np.all(upper, axis=3), axis=1) #(512, 1, 256, 128)
            upper = np.repeat(upper, 3, axis=1)
            img_a = copy.deepcopy(img)
            index = np.random.permutation(img.shape[0])
            img_r = img[index]                                  # [512, 3, 256, 128]
            msk_r = upper[index]                               # [512, 3, 256, 128]
            img_a[upper] = img_r[msk_r]

            # pant sampling
            pant=(seg==np.array([192,0,0])) #(512, 256, 128, 3)
            pant=np.expand_dims(np.all(pant, axis=3), axis=1) #(512, 256, 128)
            pant = np.repeat(pant, 3, axis=1)
            index = np.random.permutation(img.shape[0])
            img_r = img[index]  # [64, 3, 256, 128]
            msk_r = pant[index]  # [64, 6, 256, 128]
            img_a[pant] = img_r[msk_r]

            img = torch.cat([img, img_a], dim=0)
            vid = torch.cat([vid, vid], dim=0)'''

            img = img.to(device)
            target = vid.to(device)
            target_cam = target_cam.to(device)
            target_view = target_view.to(device)

            img_cc = img_cc.to(device)
            target_cc = vid_cc.to(device)
            target_cam_cc = target_cam_cc.to(device)
            target_view_cc = target_view_cc.to(device)

            with amp.autocast(enabled=True):
                score, feat = model(img, target, cam_label=target_cam, view_label=target_view )
                score_cc, feat_cc = model(img_cc, target_cc, cam_label=target_cam_cc, view_label=target_view_cc )
                
                #loss = 0.5*loss_fns[0](score, feat, target, target_cam) + 0.5*loss_fns[1](score_cc, feat_cc, target_cc, target_cam_cc)
            loss_0 = 0.7*loss_fns[0](score, feat, target, target_cam)
            loss_1 = 0.3*loss_fns[1](score_cc, feat_cc, target_cc, target_cam_cc)
            loss_list = [loss_0, loss_1]
                #loss = loss_0 #+loss_1
            #scaler.scale(loss).backward()
            scale = [0.1, 0.9]
            
            if True:
                grads = {}
                scale = {}
                loss_data = {}
                for t in range(2):
                    optimizer.zero_grad()
                    loss_data[t] = loss_list[t].data
                    #scaler.scale(loss_list[t]).backward()
                    loss_list[t].backward()
                    grads[t]=[]
                    for param in model.parameters():
                        if param.grad is not None:
                            grads[t].append(torch.tensor(param.grad.data.clone(), requires_grad=False))
                    
                gn = gradient_normalizers(grads, loss_data, 'loss+')
                for t in range(2):
                    for gr_i in range(len(grads[t])):
                        grads[t][gr_i] = grads[t][gr_i] / gn[t]
                
                # Frank-Wolfe iteration to compute scales. 
                #print(grads[0][0])
                sol, min_norm = MinNormSolver.find_min_norm_element([grads[t] for t in [0, 1]])
                for i, t in enumerate([0,1]):
                    scale[t] = float(sol[i])
                
                #del score,feat,score_cc,feat_cc, loss_list,  loss_0, loss_1
                
                #print(torch.cuda.memory_allocated())
                optimizer.zero_grad()
                #for i, t in enumerate([0, 1]):
                with amp.autocast(enabled=True):
                        score, feat = model(img, target, cam_label=target_cam, view_label=target_view )
                        score_cc, feat_cc = model(img_cc, target_cc, cam_label=target_cam_cc, view_label=target_view_cc )
                        loss_0 = loss_fns[0](score, feat, target, target_cam)
                        loss_1 = loss_fns[1](score_cc, feat_cc, target_cc, target_cam_cc)
                        loss = scale[0]*loss_0 + scale[1]*loss_1
                #loss.backward()
                scaler.scale(loss).backward()
            else:
              loss = loss_0
              scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            '''writer.add_scalar('weight/weight_sc', scale[0], global_step=iter)
            writer.add_scalar('loss/loss_sc', loss_0, global_step=iter)
            writer.add_scalar('weight/weight_cc', scale[1], global_step=iter)
            writer.add_scalar('loss/loss_cc', loss_1, global_step=iter)
            writer.add_scalar('loss/ratio', loss_1/loss_0, global_step=iter)
            writer.add_scalar('weight/ratio', scale[1]/scale[0], global_step=iter)'''
            iter+=1

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()
            if isinstance(score, list):
                #acc =  (score[0].max(1)[1] == target).float().mean()
                acc = ( (score[0].max(1)[1] == target).float().mean() + (score_cc[0].max(1)[1] == target_cc).float().mean() )/2
            else:
                #acc =  (score.max(1)[1] == target).float().mean()
                #print(score.max(1)[1])
                #print(target)
                acc = ( (score.max(1)[1] == target).float().mean() + (score_cc.max(1)[1] == target_cc).float().mean() )/2

            loss_meter.update(loss.item(), img.shape[0])
            acc_meter.update(acc, 1)
            weight_meter.update(scale[0], 1)
            weight_meter_cc.update(scale[1], 1)

            torch.cuda.synchronize()
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    if (n_iter + 1) % log_period == 0:
                        base_lr = scheduler._get_lr(epoch)[0] if cfg.SOLVER.WARMUP_METHOD == 'cosine' else scheduler.get_lr()[0]
                        logger.info("Epoch[{}] Iter[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}, Weight: {:.3f}"
                                    .format(epoch, (n_iter + 1), len(train_loader), loss_meter.avg, acc_meter.avg, base_lr, weight_meter.avg))
            else:
                if (n_iter + 1) % log_period == 0:
                    base_lr = scheduler._get_lr(epoch)[0] if cfg.SOLVER.WARMUP_METHOD == 'cosine' else scheduler.get_lr()[0]
                    logger.info("Epoch[{}] Iter[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}, Weight: {:.3f}, CC_Weight: {:.3f}"
                                .format(epoch, (n_iter + 1), len(train_loader), loss_meter.avg, acc_meter.avg, base_lr, weight_meter.avg, weight_meter_cc.avg))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.SOLVER.WARMUP_METHOD == 'cosine':
            scheduler.step(epoch)
        else:
            scheduler.step()
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per epoch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch * (n_iter + 1), train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _, cloth_ids) in enumerate(val_loader):
                        with torch.no_grad():
                            img = img.to(device)
                            camids = camids.to(device)
                            target_view = target_view.to(device)
                            feat = model(img, cam_label=camids, view_label=target_view)
                            evaluator.update((feat, vid, camid, cloth_ids))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _, cloth_ids) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        camids = camids.to(device)
                        target_view = target_view.to(device)
                        feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, vid, camid, cloth_ids))
                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                torch.cuda.empty_cache()
            writer.add_scalar('metric/mAP', mAP, global_step=epoch)
            writer.add_scalar('metric/top1', cmc[0], global_step=epoch)
            writer.add_scalar('metric/combine', cmc[0]+mAP, global_step=epoch)

def euclidean_distance(qf, gf):
    m = qf.shape[0]
    n = gf.shape[0]
    dist_mat = torch.pow(qf, 2).sum(dim=1, keepdim=True).expand(m, n) + \
               torch.pow(gf, 2).sum(dim=1, keepdim=True).expand(n, m).t()
    dist_mat.addmm_(1, -2, qf, gf.t())
    return dist_mat.cpu().numpy()

def reshape_transform(tensor, height=16, width=8):
    #print(tensor.shape)
    result = tensor[:, 1:, :].reshape(tensor.size(0),
                                      height, width, tensor.size(2))
    #print(result.shape)
    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)

    evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []
    cloth_list = []
    all_avg_dist = 0
    all_ori_dist = 0
    cnt = 0
    high_cnt = 0
    target_layers = [model.base.blocks[-1].norm1]
    #cam = GradCAM(model=model.base, target_layers=target_layers, use_cuda=True,reshape_transform=reshape_transform)
    

    for n_iter, (img, pid, camid, camids, target_view, imgpath, cloth_ids) in enumerate(val_loader):
        '''img = img.to(device)
        targets = None#[ClassifierOutputTarget(pid[0])]
        input = img#[1].unsqueeze(0)#.permute(0,2,3,1)
        
        grayscale_cam = cam(input_tensor=input, targets=targets)
        print(grayscale_cam.shape)
        # In this example grayscale_cam has only one image in the batch:
        for i in range(len(img)):
          grayscale_cam_i = grayscale_cam[i, :]
          #rgb_img = cv2.cvtColor(np.array(input[0].cpu()).transpose(1,2,0), cv2.COLOR_RGB2BGR)
          rgb_img = cv2.imread(imgpath[i])
          rgb_img = cv2.resize(rgb_img, (128, 256))
          rgb_img = np.float32(rgb_img) / 255
          #print(grayscale_cam)
          visualization = show_cam_on_image(rgb_img, grayscale_cam_i, use_rgb=False)
          cv2.imwrite('visual/cam'+str(i)+'.png', visualization)
        exit()'''

        with torch.no_grad():
            img = img.to(device)
            camids = camids.to(device)
            target_view = target_view.to(device)
            feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, pid, camid, cloth_ids))
            img_path_list.extend(imgpath)
            cloth_list.extend(cloth_ids)
    feats = torch.cat(evaluator.feats, dim=0)
    feats = torch.nn.functional.normalize(feats, dim=1, p=2)
    sim = euclidean_distance(feats, feats)
    f = open('ratio.list', 'w')
    ori_cloth_ids = np.array(cloth_list[:9576])#ltcc 9576 prcc 17896
    for i in range(len(img_path_list)):
      filename = img_path_list[i].split('/')[-1]
      if filename[0]=='w':
        #ori_file = filename[14:] #ltcc
        ori_file = '_'.join(filename.split('_')[2:])
        idx = img_path_list.index(ori_file)
        cloth = int(cloth_list[i])
        same_cloth_dist = sim[i][:9576][ori_cloth_ids==cloth]
        avg_dist = sum(same_cloth_dist)/len(same_cloth_dist)
        
        ori_dist = sim[i][idx]
        
        if avg_dist<ori_dist:
          f.writelines(filename+'\n')
          high_cnt +=1
        all_avg_dist+=avg_dist
        all_ori_dist+=ori_dist
        cnt+=1
      img_path_list[i] = filename
    print(all_avg_dist/cnt)
    print(all_ori_dist/cnt)
    print(high_cnt)
    exit()
    cmc, mAP, _, _, _, _, _ = evaluator.compute(img_path_list = img_path_list)
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]


