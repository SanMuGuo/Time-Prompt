import csv
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat
from torch import optim
from torch.optim import lr_scheduler
from tqdm import tqdm

from data_provider.data_factory import data_provider
from models import build_model
from utils.experiment import build_decoder_input, ensure_dir, slice_forecast_output
from utils.metrics import metric
from utils.tools import EarlyStopping

warnings.filterwarnings('ignore')


class Exp_Long_Term_Forecast:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = bool(args.use_amp and self.device.type == 'cuda')
        print(f'Using device: {self.device}')

        self.model = build_model(args).float().to(self.device)
        self.criterion = nn.MSELoss()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        # Count trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f'Trainable parameters: {total_params:,}')

    def _get_data(self, flag):
        return data_provider(self.args, flag)

    def _select_optimizer(self):
        optimizer_name = self.args.optimizer.lower()
        optimizer_cls = optim.AdamW if optimizer_name == 'adamw' else optim.Adam

        # Grouped learning rates: LoRA needs smaller LR to preserve pretrained knowledge
        lora_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'lora_' in name:
                lora_params.append(param)
            else:
                other_params.append(param)

        lora_lr = self.args.learning_rate * 0.05
        if lora_params:
            param_groups = [
                {'params': lora_params, 'lr': lora_lr},
                {'params': other_params, 'lr': self.args.learning_rate},
            ]
            self._max_lrs = [lora_lr, self.args.learning_rate]
            print(f'Optimizer: {optimizer_name} | LR: LoRA={lora_lr:.6f}, Other={self.args.learning_rate:.6f}')
            return optimizer_cls(param_groups, weight_decay=self.args.weight_decay)

        self._max_lrs = self.args.learning_rate
        print(f'Optimizer: {optimizer_name} | LR: {self.args.learning_rate:.6f}')
        return optimizer_cls(
            self.model.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )

    def _forward_batch(self, batch):
        batch_x, batch_y, batch_x_mark, batch_y_mark = batch
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)
        dec_inp = build_decoder_input(batch_y, self.args.label_len, self.args.pred_len, self.device)

        with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            outputs, targets = slice_forecast_output(
                outputs,
                batch_y,
                self.args.pred_len,
                self.args.features,
            )
            loss = self.criterion(outputs, targets)
        return loss, outputs, targets

    def vali(self, data_loader):
        losses = []
        self.model.eval()
        with torch.no_grad():
            progress_bar = tqdm(data_loader, desc='Validating', leave=False)
            for batch in progress_bar:
                loss, _, _ = self._forward_batch(batch)
                losses.append(loss.item())
                progress_bar.set_postfix({'val_loss': f'{np.mean(losses):.7f}'})
        self.model.train()
        return float(np.mean(losses)) if losses else np.inf

    def _save_training_config(self, setting):
        """Save full training config as JSON for reproducibility."""
        config_dir = ensure_dir(os.path.join(self.args.log_dir, 'configs'))
        config_path = os.path.join(config_dir, f'{setting}.json')
        config = {k: str(v) if not isinstance(v, (int, float, bool, type(None), list)) else v
                  for k, v in vars(self.args).items()}
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

    def train(self, setting):
        _, train_loader = self._get_data('train')
        _, vali_loader = self._get_data('val')
        _, test_loader = self._get_data('test')

        checkpoint_dir = ensure_dir(os.path.join(self.args.checkpoints, setting))
        optimizer = self._select_optimizer()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        scheduler = lr_scheduler.OneCycleLR(
            optimizer=optimizer,
            steps_per_epoch=max(train_steps, 1),
            pct_start=self.args.pct_start,
            epochs=self.args.train_epochs,
            max_lr=self._max_lrs,
        )

        # Save config and prepare epoch-level CSV log
        self._save_training_config(setting)
        epoch_log_dir = ensure_dir(os.path.join(self.args.log_dir, 'epoch_logs'))
        epoch_log_path = os.path.join(epoch_log_dir, f'{setting}.csv')

        print(f'Epoch log: {epoch_log_path}')
        train_start = time.time()

        csv_file = open(epoch_log_path, 'w', newline='', encoding='utf-8')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            'epoch', 'train_loss', 'vali_loss', 'test_loss',
            'lr_main', 'lr_lora', 'epoch_time_s', 'early_stop_counter',
        ])

        try:
            for epoch in range(self.args.train_epochs):
                epoch_losses = []
                self.model.train()
                epoch_start = time.time()

                progress_bar = tqdm(
                    enumerate(train_loader),
                    total=train_steps,
                    desc=f'Epoch {epoch + 1}/{self.args.train_epochs}',
                    leave=True,
                )

                for _, batch in progress_bar:
                    optimizer.zero_grad(set_to_none=True)
                    loss, _, _ = self._forward_batch(batch)
                    epoch_losses.append(loss.item())

                    if self.use_amp:
                        self.scaler.scale(loss).backward()
                        if self.args.max_grad_norm > 0:
                            self.scaler.unscale_(optimizer)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        if self.args.max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                        optimizer.step()

                    scheduler.step()
                    progress_bar.set_postfix({'loss': f'{loss.item():.7f}'})

                train_loss = float(np.mean(epoch_losses)) if epoch_losses else np.inf
                vali_loss = self.vali(vali_loader)
                test_loss = self.vali(test_loader)
                epoch_cost = time.time() - epoch_start

                # Extract current learning rates
                lr_main = optimizer.param_groups[-1]['lr']
                lr_lora = optimizer.param_groups[0]['lr'] if len(optimizer.param_groups) > 1 else lr_main

                print(
                    f'\nEpoch {epoch + 1} cost time: {epoch_cost:.2f}s\n'
                    f'Epoch {epoch + 1}, Steps: {train_steps} | '
                    f'Train Loss: {train_loss:.7f}, Vali Loss: {vali_loss:.7f}, Test Loss: {test_loss:.7f} | '
                    f'LR: {lr_main:.2e}'
                )

                early_stopping(vali_loss, self.model, checkpoint_dir)

                # Write epoch-level log (after early_stopping to get correct counter)
                csv_writer.writerow([
                    epoch + 1, f'{train_loss:.7f}', f'{vali_loss:.7f}', f'{test_loss:.7f}',
                    f'{lr_main:.2e}', f'{lr_lora:.2e}', f'{epoch_cost:.2f}',
                    early_stopping.counter,
                ])
                csv_file.flush()

                if early_stopping.early_stop:
                    print('Early stopping')
                    break
        finally:
            csv_file.close()

        total_train_time = time.time() - train_start
        print(f'Total training time: {total_train_time:.1f}s ({total_train_time/60:.1f}min)')

        best_model_path = os.path.join(checkpoint_dir, 'checkpoint.pth')
        state_dict = torch.load(best_model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data('test')
        if test:
            print('loading model')
            model_path = os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)

        preds = []
        trues = []

        self.model.eval()
        with torch.no_grad():
            progress_bar = tqdm(test_loader, desc='Testing', leave=True)
            for batch in progress_bar:
                _, outputs, batch_y = self._forward_batch(batch)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if test_data.scale and self.args.inverse:
                    shape = batch_y.shape
                    if outputs.shape[-1] != batch_y.shape[-1]:
                        repeats = int(batch_y.shape[-1] / outputs.shape[-1])
                        outputs = np.tile(outputs, [1, 1, repeats])
                    outputs = test_data.inverse_transform(outputs.reshape(shape[0] * shape[1], -1)).reshape(shape)
                    batch_y = test_data.inverse_transform(batch_y.reshape(shape[0] * shape[1], -1)).reshape(shape)

                preds.append(outputs)
                trues.append(batch_y)
                progress_bar.set_postfix({'samples': f'{sum(item.shape[0] for item in preds)}'})

        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])

        result_dir = ensure_dir(os.path.join(self.args.results_dir, setting))
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print(f'mse:{mse}, mae:{mae}')

        ensure_dir(self.args.log_dir)
        log_path = os.path.join(self.args.log_dir, f'{self.args.model}.txt')
        with open(log_path, 'a', encoding='utf-8') as file:
            file.write(f'Model: {self.args.model}, Seed: {self.args.fix_seed}, Setting: {setting}\n')
            file.write(f'mse:{mse}, mae:{mae}, rmse:{rmse}, mape:{mape}, mspe:{mspe}\n\n')

        savemat(os.path.join(result_dir, 'metrics.mat'), {'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe})
        savemat(os.path.join(result_dir, 'pred.mat'), {'pred': preds})
        savemat(os.path.join(result_dir, 'true.mat'), {'true': trues})
