import os
import torch.optim as optim
from config import get_cfg_defaults
from data_load import *
from data_process import *
from model import *
from utils import *
def train(epoch, model, train_set, device,optimizer, scheduler,  alpha, beta):
    _loss = 0
    _loss_kl = 0
    # 分类损失函数
    criterion = nn.CrossEntropyLoss()
    auxi_cross_entropy = nn.CrossEntropyLoss(reduction='none')

    # # 回归损失函数
    # criterion = nn.MSELoss()  # 改为均方误差损失
    # auxi_mse_loss = nn.MSELoss(reduction='none')  # 改为均方误差损失

    model.train() # 换模型为训练模式（启用Dropout/BatchNorm等训练行为）
    print("Start training ... ")

    for batch, (drug_data, exp, mut, meth, path, label) in enumerate(train_set):
        drug_fp = [drug_data[i].to(device) for i in range(len(drug_data))]
        exp = exp.to(device)
        mut = mut.to(device)
        meth = meth.to(device)
        path = path.to(device)
        label = label.to(device)
        optimizer.zero_grad() # 清空上一轮的梯度

        out, auxi_out, mul, std, p = model(drug_fp, [exp, mut, meth, path]) # 模型预测

        variance_dul = std ** 2
        variance_dul = variance_dul.view(variance_dul.shape[0], -1)
        mul = mul.view(mul.shape[0], -1)
        loss_cls = criterion(out, label)
        # Loss HCR
        loss_exp_batch = auxi_cross_entropy(out, label)
        loss_exp = torch.sum(loss_exp_batch * ((p[:, 0]) * (1 - p[:, 1]) * (1 - p[:, 2]))) / p.shape[0]
        loss_mut_batch = auxi_cross_entropy(out, label)
        loss_mut = torch.sum(loss_mut_batch * ((p[:, 0]) * (1 - p[:, 1]) * (p[:, 2]))) / p.shape[0]
        loss_meth_batch = auxi_cross_entropy(out, label)
        loss_meth = torch.sum(loss_meth_batch * ((p[:, 2]) * (1 - p[:, 0]) * (1 - p[:, 1]))) / p.shape[0]

        # # Loss HCR (改为MSE版本),回归
        # loss_exp_batch = auxi_mse_loss(out, label)
        # loss_exp = torch.sum(loss_exp_batch * ((p[:, 0]) * (1 - p[:, 1]) * (1 - p[:, 2]))) / p.shape[0]
        #
        # loss_mut_batch = auxi_mse_loss(out, label)
        # loss_mut = torch.sum(loss_mut_batch * ((p[:, 0]) * (1 - p[:, 1]) * (p[:, 2]))) / p.shape[0]
        #
        # loss_meth_batch = auxi_mse_loss(out, label)
        # loss_meth = torch.sum(loss_meth_batch * ((p[:, 2]) * (1 - p[:, 0]) * (1 - p[:, 1]))) / p.shape[0]
        # LossTTL和LossHCR
        if epoch > 5:
            loss_fusion = loss_cls + beta * (loss_exp + loss_mut + loss_meth)
        else:
            loss_fusion = loss_cls
        # Loss DR
        loss_kl = torch.sum(((variance_dul + mul ** 2 - torch.log(variance_dul) - 1) * 0.5), dim=1)
        loss_kl = torch.mean(loss_kl)
        loss = loss_fusion + alpha * loss_kl
        loss.backward()
        optimizer.step()
        _loss += loss.item()
        _loss_kl += loss_kl.item()
    scheduler.step()
    return _loss / len(train_set), _loss_kl / len(train_set)

def valid(test_set, model, device):
    softmax = nn.Softmax(dim=1)
    n_classes = 2
    with torch.no_grad():
        model.eval()
        # TODO: more flexible
        num = [0.0 for _ in range(n_classes)]
        acc = [0.0 for _ in range(n_classes)]

        for batch, (drug_data, exp, mut, meth, path, label) in enumerate(test_set):
            drug_fp = [drug_data[i].to(device) for i in range(len(drug_data))]
            exp = exp.to(device)
            mut = mut.to(device)
            meth = meth.to(device)
            path = path.to(device)
            label = label.to(device)
            out, auxi_out, mul, std, p = model(drug_fp, [exp, mut, meth, path]) # 模型预测
            prediction = softmax(out)

            for i in range(exp.shape[0]):
                ma = np.argmax(prediction[i].cpu().data.numpy())
                num[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == ma:
                    acc[label[i]] += 1.0
    return sum(acc) / sum(num)

def main():
    # ----config
    cfg = get_cfg_defaults()
    if not os.path.exists(cfg['path']['savedir']):
        os.makedirs(cfg['path']['savedir'])
    set_seed(2020)
    # data load
    ## 不打**可以吗？？
    drug_feature, mut_feature, exp_feature, methy_feature, pathway_feature, pair, depmap_id, drug_id = dataload(**cfg)
    # # drugfeature{'drug1':[[morgan_fp],[ espf_fp],[pubchem_fp]]};cell feature df row:cell column:gene
    print("load %s drugs and %s cell lines. total %s pairs" % (len(drug_id), len(depmap_id), len(pair)))
    # set device
    device = torch.device('cuda:%s' % cfg['model']['cuda_id'] if torch.cuda.is_available() else "cpu")
    #
    # # split train and test sets
    train_set, test_set, val_set = data_process(drug_feature, mut_feature, exp_feature, methy_feature, pathway_feature,
                                                 pair,
                                                 depmap_id, drug_id,'random')
    # # create model
    model = BANDRP(cell_exp_dim=exp_feature.shape[-1], cell_mut_dim=mut_feature.shape[-1],
                cell_meth_dim=methy_feature.shape[-1], cell_path_dim=pathway_feature.shape[-1], **cfg).to(device)
    learning_rate = 0.001
    lr_decay_step = 70
    lr_decay_ratio = 0.1
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=1e-4)

    # 逐步降低学习率
    scheduler = optim.lr_scheduler.StepLR(optimizer, lr_decay_step, lr_decay_ratio)
    alpha = 1e-3
    beta = 0.5
    best_acc = 0.0
    for epoch in range(cfg['model']['epoch']):
        print('Epoch: {}: '.format(epoch))
        epoch_loss,epoch_loss_kl = train(epoch,model,train_set,device,optimizer,scheduler,alpha,beta)
        acc = valid(test_set,model,device)
        if acc > best_acc and epoch:
            best_acc = float(acc)
            model_name = 'epoch_{}_acc_{}.pth'.format(epoch, acc)
            saved_dict = {'acc': acc,
                          'model': model.state_dict(),
                          'optimizer': optimizer.state_dict(),
                          'scheduler': scheduler.state_dict()}
            save_dir = os.path.join(cfg['path']['savedir'], model_name)
            torch.save(saved_dict, save_dir)
            print('The best model has been saved at {}.'.format(save_dir))
            print("Loss: {:.3f}, Acc: {:.3f}".format(epoch_loss, acc))
        else:
            print("Loss: {:.3f}, Acc: {:.3f}, Best Acc: {:.3f}".format(epoch_loss, acc, best_acc))

        # 输出loss信息
        print("Loss: {:.3f}, Acc: {:.3f}".format(epoch_loss, acc))

    # test
    # model = BANDRP(cell_exp_dim=exp_feature.shape[-1], cell_mut_dim=mut_feature.shape[-1],
    #             cell_meth_dim=methy_feature.shape[-1], cell_path_dim=pathway_feature.shape[-1], **cfg).to(device)
    # model.load_state_dict(torch.load((cfg['path']['savedir'] + '/model.pt')))
    # epoch_test_loss, mse, rmse, mae, r2, pearson, pearson_p_value, spearman, spearman_p_value = test(model, test_set,
    #                                                                                                  myloss)
    # critier = [mse, rmse, mae, r2, pearson, pearson_p_value, spearman,
    #            spearman_p_value]
    # row = [str(i)[:8] for i in critier]
    # table = print_table(row, only_test=True)
    # save_ouput(0, epoch_test_loss, table, cfg['path']['savedir'],"test")

if __name__ == "__main__":
    main()