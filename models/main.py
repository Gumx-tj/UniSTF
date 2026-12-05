import os
import re
import time
import pandas as pd
import random
from model import UniSTF
from DataFactory import *
import torch.optim as optim
from collections import Counter

class arg:
    dataset = [
        #         'sz19_30min_1000m.npy',
        #               'sz16_15min_2000m.npy'
        #                 'sh2020_60min_2000m.npy',
        #               'metrosz19_15min_1000m_dualChannel.npy','bussz19_15min_1000m_dualChannel.npy',
                       'BJ15_30min_QHm.npy',
        #                'SH22_30min_QHm.npy',
        # 'NYC21_15min_IoQHm.npy' ,'TJ22_30min_QHm.npy' ,'NJ22_30min_QHm.npy',
    ]
    mode = 'training'  # 'training','turning','inference'
    load_para = True if mode == 'turning' else False
    load_para_path = 'turning.pt'  # 'training.pt'
    # The same city may encompass different types of traffic activities
    zero_few_domin = {'O': 1, 'D': 1, 'S': 1}
    time_dim = 6
    gdPOI_dim = 11
    len_his = 6
    len_pre = 6
    # model settings
    patch_sizeH = 8
    patch_sizeW = 8
    t_patch_size = 2
    mask_ratio_rand = 0.5
    embed_dim = 512
    ## - encoder
    en_depth = 6
    en_head = 8
    en_depth_cd = 4
    en_head_cd = 8
    num_memory = 128
    ## - decoder
    de_depth = 6
    instruct_st = True
    prompt_st = True if mode != 'training' else False
    wo_anchor = True
    wo_cross_branch = True
    freeze_para = 1 if mode == 'turning' else 0

    # data split
    train_percent = 0.8
    val_percent = 0.1
    turn_rate = 0.25
    few_shot_ratio = 1 # for few-shot setting

    # training parameters
    epochs = 200
    batch_size = 64
    early_stop = 4
    lr = 1e-4
    clip_grad = 1
    # early_stopping
    mode_loss = 'min'
    ckpt_path = mode + '.pt'
    seed = 24


def setup_init(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# the validation error logger
class TestLossRecorder:
    def __init__(self, domain_labels):
        """
        :param domain_labels:  ['domain_0', ...]
        """
        self.domain_labels = domain_labels
        self.loss_df = pd.DataFrame(columns=domain_labels)
        self.current_epoch = -1

    def record_epoch(self, domain_loss_dict, save_path=None):
        """
        :param domain_loss_dict:  {domain_label: loss}
        """
        self.current_epoch += 1

        epoch_data = {
            label: domain_loss_dict.get(label, np.nan)
            for label in self.domain_labels
        }

        self.loss_df = pd.concat([
            self.loss_df,
            pd.DataFrame(epoch_data, index=[self.current_epoch])
        ])

        # save loss
        if save_path:
            self.loss_df.to_csv(save_path)

        return self.loss_df.copy()

dconf = arg()
setup_init(dconf.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# UniMST
net = UniSTF(
    embed_dim=dconf.embed_dim,t_patch_size=dconf.t_patch_size,patch_sizeH=dconf.patch_sizeH,
    patch_sizeW=dconf.patch_sizeW,len_his=dconf.len_his,len_pre=dconf.len_pre,time_dim=dconf.time_dim,
    gdPOI_dim=dconf.gdPOI_dim,en_depth=dconf.en_depth,en_head=dconf.en_head,en_depth_cd=dconf.en_depth_cd,
    en_head_cd=dconf.en_head_cd,de_depth=dconf.de_depth,num_memory=dconf.num_memory,
    instruct_st=dconf.instruct_st,prompt_st=dconf.prompt_st,
    wo_anchor=dconf.wo_anchor,wo_cross_branch=dconf.wo_cross_branch).to(device)


def freeze_parameters(model):
    for name, param in model.named_parameters():
        # Freeze the self-attention and feedforward networks in `backbone_tr` and `dec_transformer`
        if re.search(r"(backbone_tr)\.layers\.\d+\.(self_attn|linear1|linear2)", name):
            param.requires_grad = False

        # Freeze the cross-channel attention parameters in `cross_st`（cross_st.0.mha1, cross_st.1.mha2 etc.）
        if "cross_st" in name and "self_attn_c" in name:
            param.requires_grad = False

if dconf.freeze_para:
    freeze_parameters(net)

# data loading
train_data_all,turn_data_all,test_data_all, val_data_all, poi_norm= data_load_main(
        dconf.dataset,dconf.zero_few_domin,dconf.batch_size,dconf.len_his,dconf.len_pre,
        train_percent=dconf.train_percent, val_percent =dconf.val_percent, turn_rate=dconf.turn_rate,
        few_shot_ratio= dconf.few_shot_ratio)
# print(Counter([turn_data_all[i][0] for i in range(len(turn_data_all))]))
# doamin data sampling
def dynamic_sample(lst, target_length):
    n = len(lst)
    if n >= target_length:
        # sample directly without duplicates
        return random.sample(lst, target_length)
    else:
        # Resampling with duplicates permitted
        return random.choices(lst, k=target_length)

class BalancedDataLoader:
    def __init__(self, domain_batches):
        self.domain_batches = domain_batches
        self.domain_dict = self._group_batches_by_domain()
        self.min_batch_count = self._get_min_batch_count()

    def _group_batches_by_domain(self):
        domain_dict = {}
        for domain, batch in self.domain_batches:
            if domain not in domain_dict:
                domain_dict[domain] = []
            domain_dict[domain].append(batch)
        return domain_dict

    def _get_min_batch_count(self):
        # Retrieve the minimum batch size for the domain datasets
        min_batch_count = min(len(batches) for batches in self.domain_dict.values())
        return min_batch_count

    def get_balanced_batch(self):
        balanced_batches = []
        for domain, batches in self.domain_dict.items():
            selected_batches = dynamic_sample(batches, self.min_batch_count)
            selected_batches = [(domain, i) for i in selected_batches]
            balanced_batches.extend(selected_batches)

        random.shuffle(balanced_batches)
        return balanced_batches

    def get_epoch_batches(self):
        return self.get_balanced_batch()

torch.autograd.set_detect_anomaly(True)
if dconf.freeze_para:
    optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, net.parameters()),
    lr=dconf.lr)
else:
    optimizer = optim.AdamW(net.parameters(), lr=dconf.lr)

scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=50)

if dconf.load_para:
    if torch.cuda.is_available():
        net.load_state_dict(torch.load(dconf.load_para_path),strict=False)
    else:
        net.load_state_dict(torch.load(dconf.load_para_path,map_location=torch.device('cpu')),strict=False)
    print('The pre-trained parameter is loaded!')

def model_forward(model,device,batch_x,batch_time,time_top,x_poi,mode='training',mask_ratio_rand=0.5):
    batch_x = batch_x.to(torch.float32).to(device)
    batch_time = batch_time.to(torch.float32).to(device)
    time_top = time_top.to(torch.float32).to(device)
    x_poi = x_poi.to(torch.float32).to(device)
    pred,target,loss1,mask = model(batch_x,batch_time,time_top,x_poi,mode=mode,mask_ratio_rand=mask_ratio_rand)
    return pred,target,loss1,mask

def forward_backward(model,device,batch_x,batch_time,time_top,x_poi,mode='training',mask_ratio_rand=0.5):
    pred,target,loss1,mask_rmase = model_forward(model,device,batch_x,batch_time,time_top,x_poi,mode,mask_ratio_rand)
    if mode == 'inference':
        crloss_rmse,crloss_mae,crloss_mape,crloss_num =model.rev_predLoss(pred,target,mask_rmase,mode)
        return loss1.cpu().item(),mask_rmase.sum().cpu().item(),crloss_rmse,crloss_mae,crloss_mape,crloss_num
    elif mode in ['training_valid','turning_valid']:
        crloss_rmse,crloss_num = model.rev_predLoss(pred,target,mask_rmase,mode)
        return loss1.cpu().item(),mask_rmase.sum().cpu().item(),crloss_rmse,crloss_num
    else:
        loss1.backward()
        crloss_rmse,crloss_num = model.rev_predLoss(pred,target,mask_rmase,mode)
        return loss1.cpu().item(),mask_rmase.sum().cpu().item(),crloss_rmse,crloss_num

# one training step, mode == 'training','turning'
def run_step(model,device,batch_x,batch_time,time_top,x_poi,mode='training',mask_ratio_rand=0.5):
    assert mode in ['training','turning']
    optimizer.zero_grad()
    loss,mask_num,crloss_rmse,crloss_num = forward_backward(model,device,batch_x,batch_time,time_top,x_poi,mode,mask_ratio_rand)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = dconf.clip_grad)
    optimizer.step()
    return loss,mask_num,crloss_rmse,crloss_num


# for validing and inference one domain
def test_forward(model, device, test_data_tuple, mode='inference'):
    assert mode in ['training_valid', 'turning_valid', 'inference']
    domain_id, test_loader = test_data_tuple
    x_poi = poi_norm[domain_id[:-2]]

    with torch.no_grad():
        if mode in ['training_valid', 'turning_valid']:
            loss_all, mask_num_all, crloss_rmse_all, crloss_num_all = 0.0, 0.0, 0.0, 0.0
            for _, batch in enumerate(test_loader):
                x, x_time, time_top = batch
                loss, mask_num, crloss_rmse, crloss_num = forward_backward(model, device, x, x_time, time_top, x_poi,
                                                                           mode, dconf.mask_ratio_rand)
                loss_all += loss * mask_num
                mask_num_all += mask_num
                crloss_rmse_all += crloss_rmse * crloss_num
                crloss_num_all += crloss_num

            valid_epoch_rmse = loss_all / mask_num_all
            valid_epoch_rmse_error = crloss_rmse_all / crloss_num_all
            # print('domain:{}, validing loss:{}, validing rmse:{}'.format(domain_id, valid_epoch_rmse,
            #                                                              valid_epoch_rmse_error))
            return valid_epoch_rmse, valid_epoch_rmse_error

        elif mode == 'inference':
            loss_all, mask_rmse_all, crloss_rmse_all, crloss_num_all, crloss_mae_all, crloss_mape_all = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            for _, batch in enumerate(test_loader):
                x, x_time, time_top = batch
                loss, mask_rmse, crloss_rmse, crloss_mae, crloss_mape, crloss_num = forward_backward(
                    model, device, x, x_time, time_top, x_poi, mode, dconf.mask_ratio_rand)
                loss_all += loss * mask_rmse
                mask_rmse_all += mask_rmse
                crloss_rmse_all += crloss_rmse * crloss_num
                crloss_num_all += crloss_num
                crloss_mae_all += crloss_mae * crloss_num
                crloss_mape_all += crloss_mape * crloss_num

            loss = loss_all / mask_rmse_all
            crloss_rmse = crloss_rmse_all / crloss_num_all
            crloss_mae = crloss_mae_all / crloss_num_all
            crloss_mape = crloss_mape_all / crloss_num_all
            return loss, crloss_rmse, crloss_mae, crloss_mape

train_RMSE,train_realRMSE,turn_RMSE,turn_realRMSE,val_RMSE_tr,val_realRMSE_tr = [],[],[],[],[],[]
val_RMSE_tu,val_realRMSE_tu = [],[]

if dconf.mode =='training':
    train_data = train_data_all
    val_data = val_data_all
else:
    train_data = turn_data_all
    val_data = val_data_all

train_data = BalancedDataLoader(train_data)
domains = [data_tuple[0] for data_tuple in val_data]
recorder = TestLossRecorder(domain_labels=domains)

# training
for epoch in range(1, dconf.epochs + 1):
    if dconf.mode == 'inference':
        net.eval()
        for data_tuple in test_data_all:
            loss, crloss_rmse, crloss_mae, crloss_mape = test_forward(net,device,data_tuple,mode='inference')
        break

    net.train()
    loss_all, mask_num_all, crloss_rmse_all, crloss_num_all = 0.0, 0.0, 0.0, 0.0
    start = time.time()

    for domain_id, (x, x_time, time_top) in train_data.get_epoch_batches():
        x_poi = poi_norm[domain_id[:-2]]
        loss, mask_num, crloss_rmse, crloss_num = run_step(net, device, x, x_time, time_top, x_poi,
                                                           dconf.mode, dconf.mask_ratio_rand)
        loss_all += loss * mask_num
        mask_num_all += mask_num
        crloss_rmse_all += crloss_rmse * crloss_num
        crloss_num_all += crloss_num
        print('domain:{}, {} loss:{}, {} rmse:{}'.format(domain_id, dconf.mode,loss, dconf.mode, crloss_rmse))
    end = time.time()
    # print('{} time:{} min'.format(dconf.mode, round((end - start) / 60.0, 2)))
    train_epoch_rmse = loss_all / mask_num_all
    train_epoch_rmse_error = crloss_rmse_all / crloss_num_all
    # print('epoch:{}, {} loss:{}, {} rmse:{}'.format(epoch, dconf.mode, train_epoch_rmse, dconf.mode,
    #                                                 train_epoch_rmse_error))
    if dconf.mode == 'training':
        train_RMSE.append(train_epoch_rmse)
        train_realRMSE.append(train_epoch_rmse_error)
    else:
        turn_RMSE.append(train_epoch_rmse)
        turn_realRMSE.append(train_epoch_rmse_error)
    scheduler.step()

    # 3.model validing
    net.eval()
    domain_avgRMSE_list, domain_avgError_list = [], []
    domain_loss_dict = {}
    for data_tuple in val_data:
        if dconf.mode == 'training':
            valid_rmse, valid_rmse_error = test_forward(net, device, data_tuple, mode='training_valid')
        elif dconf.mode == 'turning':
            valid_rmse, valid_rmse_error = test_forward(net, device, data_tuple, mode='turning_valid')
        domain_avgRMSE_list.append(valid_rmse)
        domain_loss_dict[data_tuple[0]] = valid_rmse
        domain_avgError_list.append(valid_rmse_error)
    if dconf.mode == 'training':
        val_RMSE_tr.append(np.mean(domain_avgRMSE_list))
        val_realRMSE_tr.append(np.mean(domain_avgError_list))
    elif dconf.mode == 'turning':
        val_RMSE_tu.append(np.mean(domain_avgRMSE_list))
        val_realRMSE_tu.append(np.mean(domain_avgError_list))
    df = recorder.record_epoch(domain_loss_dict, save_path='valid_losses.csv')

    # 4, early-stopping ---------------------
    val_RMSE = val_RMSE_tr if dconf.mode == 'training' else val_RMSE_tu
    best_score_idx = np.argmax(val_RMSE) if dconf.mode_loss == "max" else np.argmin(val_RMSE)
    if best_score_idx != 0:
        if best_score_idx == len(val_RMSE) - 1:
            torch.save(net.state_dict(), dconf.ckpt_path)
            print("<<<<<< reach best {0} : {1} >>>>>>".format('MinVal RMSEloss', val_RMSE[best_score_idx]))

        if len(val_RMSE) - best_score_idx > dconf.early_stop:
            print("<<<<<< {} without improvement in {} epoch, early stopping >>>>>>".format('Loss', dconf.early_stop))