import argparse
import os
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from config import get_cfg_defaults
from data_load import *
from data_process import *
from model import *
from utils import *
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score
import time

def train(epoch, model, train_set, device, optimizer, scheduler, alpha, beta, mask):
    exp_count_epoch = 0
    mut_count_epoch = 0
    met_count_epoch = 0
    total_missing_epoch = 0
    _loss = 0
    _loss_kl = 0
    criterion = nn.MSELoss()
    auxi_mse_loss = nn.MSELoss(reduction='none')

    model.train()
    print("Start training ... ")

    for batch, (drug_data, exp, mut, meth, label) in enumerate(train_set):
        drug_fp = drug_data.to(device)
        exp = exp.to(device)
        mut = mut.to(device)
        meth = meth.to(device)
        label = label.to(device).float()
        optimizer.zero_grad()

        out, mul, std, p = model(drug_fp, [exp, mut, meth], mask=mask)
        out = out.squeeze()
        p = p.squeeze(-1)
        exp_count_batch = p[:, 0].sum().item()
        mut_count_batch = p[:, 1].sum().item()
        met_count_batch = p[:, 2].sum().item()
        total_missing_batch = (p == 0).sum().item()
        variance_dul = std ** 2
        variance_dul = variance_dul.view(variance_dul.shape[0], -1)
        mul = mul.view(mul.shape[0], -1)

        loss_cls = criterion(out, label)

        loss_exp_batch = auxi_mse_loss(out, label)
        loss_exp = torch.sum(loss_exp_batch * ((p[:, 0]) * (1 - p[:, 1]) * (1 - p[:, 2]))) / p.shape[0]

        loss_mut_batch = auxi_mse_loss(out, label)
        loss_mut = torch.sum(loss_mut_batch * ((p[:, 0]) * (1 - p[:, 1]) * (p[:, 2]))) / p.shape[0]

        loss_meth_batch = auxi_mse_loss(out, label)
        loss_meth = torch.sum(loss_meth_batch * ((p[:, 2]) * (1 - p[:, 0]) * (1 - p[:, 1]))) / p.shape[0]

        if epoch > 5:
            loss_fusion = loss_cls + beta * (loss_exp + loss_mut + loss_meth)
        else:
            loss_fusion = loss_cls

        loss_kl = torch.sum(((variance_dul + mul ** 2 - torch.log(variance_dul) - 1) * 0.5), dim=1)
        loss_kl = torch.mean(loss_kl)

        loss = loss_fusion + alpha * loss_kl
        loss.backward()
        optimizer.step()

        _loss += loss.item()
        _loss_kl += loss_kl.item()
        exp_count_epoch += exp_count_batch
        mut_count_epoch += mut_count_batch
        met_count_epoch += met_count_batch
        total_missing_epoch += total_missing_batch
        total_missing_percent = total_missing_epoch / (len(train_set.dataset) * 3) * 100
    scheduler.step()
    return _loss / len(train_set), _loss_kl / len(train_set), int(exp_count_epoch), int(mut_count_epoch), int(
        met_count_epoch), total_missing_percent


def evaluate(data_set, model, device, mask=False):
    with torch.no_grad():
        model.eval()
        total_mse = 0.0
        total_mae = 0.0
        total_samples = 0
        all_preds = []
        all_labels = []

        for batch, (drug_data, exp, mut, meth, label) in enumerate(data_set):
            drug_fp = drug_data.to(device)
            exp = exp.to(device)
            mut = mut.to(device)
            meth = meth.to(device)
            label = label.to(device).float()

            out, mul, std, p = model(drug_fp, [exp, mut, meth], mask=mask)
            out = out.squeeze()

            mse_loss = nn.MSELoss()(out, label)
            mae_loss = nn.L1Loss()(out, label)

            total_mse += mse_loss.item() * label.size(0)
            total_mae += mae_loss.item() * label.size(0)
            total_samples += label.size(0)

            all_preds.append(out.detach().cpu().numpy())
            all_labels.append(label.detach().cpu().numpy())

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        avg_mse = total_mse / total_samples
        avg_mae = total_mae / total_samples
        rmse = np.sqrt(avg_mse)
        r2 = r2_score(all_labels, all_preds)
        pcc, _ = pearsonr(all_labels, all_preds)
        scc, _ = spearmanr(all_labels, all_preds)

        return {
            'mse': avg_mse,
            'rmse': rmse,
            'mae': avg_mae,
            'r2': r2,
            'pcc': pcc,
            'scc': scc,
            'predictions': all_preds,
            'labels': all_labels
        }

def model_test(model, test_set, device, save_results=False, save_dir=None, mask=False):
    print("\nTesting model performance on test set...")
    test_metrics = evaluate(test_set, model, device, mask=mask)

    if save_results and save_dir:
        results = {
            'metrics': test_metrics,
            'predictions': test_metrics['predictions'],
            'labels': test_metrics['labels']
        }
        torch.save(results, os.path.join(save_dir, 'test_results.pth'))
        print(f"Test results saved to {os.path.join(save_dir, 'test_results.pth')}")

    return test_metrics

def run_experiment(seed):
    print(f"\n\n=== Running experiment with seed: {seed} ===")
    cfg = get_cfg_defaults()
    if not os.path.exists(cfg['path']['savedir']):
        os.makedirs(cfg['path']['savedir'])
    set_seed(seed)

    train_mask = 'None'
    val_mask = 'None'
    test_mask = 'None'

    drug_feature, mut_feature, exp_feature, methy_feature, pair, depmap_id, drug_id = dataload(**cfg)
    print("load %s drugs and %s cell lines. total %s pairs" % (len(drug_id), len(depmap_id), len(pair)))

    device = torch.device('cuda:%s' % cfg['model']['cuda_id'] if torch.cuda.is_available() else "cpu")
    #
    train_set, test_set, val_set = data_process(drug_feature, mut_feature, exp_feature, methy_feature,
                                                pair, depmap_id, drug_id, split_method = '                                                                                                                                          ')

    model = BANDRP(cell_exp_dim=exp_feature.shape[-1], cell_mut_dim=mut_feature.shape[-1],
                   cell_meth_dim=methy_feature.shape[-1], **cfg).to(device)

    learning_rate = cfg['model']['lr']
    lr_decay_step = cfg['model']['lr_decay_step']
    lr_decay_ratio = cfg['model']['lr_decay_ratio']
    weight_decay = cfg['model']['weight_decay']

    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, lr_decay_step, lr_decay_ratio)
    alpha = cfg['model']['alpha']
    beta = cfg['model']['beta']
    best_mse = float('inf')
    best_model_path = None

    train_losses = []
    val_mses = []
    epochs_ran = []

    for epoch in range(cfg['model']['epoch']):
        print('\nEpoch: {}: '.format(epoch))
        epoch_loss, epoch_loss_kl, exp_count_epoch, mut_count_epoch, met_count_epoch, total_missing_percent = train(
            epoch, model, train_set, device, optimizer, scheduler, alpha, beta, mask=train_mask)
        print(
            f"训练集的样本数为：{len(train_set.dataset)},使用 exp 模态的样本数: {exp_count_epoch},使用 mut 模态的样本数: {mut_count_epoch},使用 met 模态的样本数: {met_count_epoch},缺失的模态总数: {total_missing_percent:.2f}%")
        val_metrics = evaluate(val_set, model, device, mask=val_mask)

        train_losses.append(epoch_loss)
        val_mses.append(val_metrics['rmse'])
        epochs_ran.append(epoch)

        if val_metrics['mse'] < best_mse and epoch:
            best_mse = float(val_metrics['mse'])
            model_name = f'best_model_seed_{seed}'
            best_model_path = os.path.join(cfg['path']['savedir'], model_name)

            saved_dict = {
                'epoch': epoch,
                'metrics': val_metrics,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict()
            }
            torch.save(saved_dict, best_model_path)
            print('The best model has been saved at {}.'.format(best_model_path))

        print(f"Training Loss: {epoch_loss:.4f}")
        print(f"Validation MSE: {val_metrics['mse']:.4f}, RMSE: {val_metrics['rmse']:.4f}, "
              f"MAE: {val_metrics['mae']:.4f}, R2: {val_metrics['r2']:.4f}, "
              f"PCC: {val_metrics['pcc']:.4f}, SCC: {val_metrics['scc']:.4f}")
        print(f"Best Validation MSE: {best_mse:.4f}")

    plt.figure(figsize=(10, 6))
    plt.plot(epochs_ran, train_losses, label='Training Loss')
    plt.plot(epochs_ran, val_mses, label='Validation MSE')
    plt.xlabel('Epoch')
    plt.ylabel('Loss/MSE')
    plt.title(f'Training and Validation Loss/MSE over Epochs (Seed: {seed})')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(cfg['path']['savedir'], f'loss_plot_seed_{seed}.png')
    plt.savefig(plot_path)
    print(f"\nLoss plot saved to {plot_path}")
    plt.close()

    test_metrics = None
    if best_model_path:
        print("\nLoading best model for testing...")
        checkpoint = torch.load(best_model_path)
        model.load_state_dict(checkpoint['model'])
        test_metrics = model_test(model, test_set, device, save_results=True, save_dir=cfg['path']['savedir'], mask=test_mask)
        print(f"Test MSE: {test_metrics['mse']:.4f}, RMSE: {test_metrics['rmse']:.4f}, "
              f"MAE: {test_metrics['mae']:.4f}, R2: {test_metrics['r2']:.4f}, "
              f"PCC: {test_metrics['pcc']:.4f}, SCC: {test_metrics['scc']:.4f}")
    else:
        print("\nNo best model found, testing current model...")
        test_metrics = model_test(model, test_set, device, save_results=True, save_dir=cfg['path']['savedir'])

    return test_metrics


def main():
    # seeds = [42]
    seeds = [2020, 42, 1234, 5678, 9999]  # 五个不同的随机种子
    all_metrics = []
    # 记录总开始时间
    total_start_time = time.time()

    for seed in seeds:
        metrics = run_experiment(seed)
        all_metrics.append(metrics)
        # 计算总运行时间
    total_elapsed = time.time() - total_start_time

    # 计算平均指标和标准差
    metrics_names = ['mse', 'rmse', 'mae', 'r2', 'pcc', 'scc']
    results = {}

    for name in metrics_names:
        values = [m[name] for m in all_metrics]
        mean_val = np.mean(values)
        std_val = np.std(values)
        results[name] = {'mean': mean_val, 'std': std_val}

    print("\n\n=== Final Results Across All Seeds (Mean ± Std) ===")
    for name in metrics_names:
        # 以 mean ± std 格式输出，保留4位小数
        print(f"{name.upper():<5}: {results[name]['mean']:.4f} ± {results[name]['std']:.4f}")
        # 打印总运行时间
    print(f"\n=== Total experiment completed in {total_elapsed:.2f} seconds ===")
    print(f"=== Average time per seed: {total_elapsed / len(seeds):.2f} seconds ===")
    return results


if __name__ == "__main__":
    main()
