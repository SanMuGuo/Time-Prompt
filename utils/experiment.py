import os

import torch


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def build_decoder_input(batch_y, label_len, pred_len, device):
    zeros = torch.zeros_like(batch_y[:, -pred_len:, :], device=device)
    return torch.cat([batch_y[:, :label_len, :], zeros], dim=1)


def slice_forecast_output(outputs, batch_y, pred_len, features):
    feature_dim = -1 if features == 'MS' else 0
    outputs = outputs[:, -pred_len:, feature_dim:]
    targets = batch_y[:, -pred_len:, feature_dim:]
    return outputs, targets


def build_setting(args):
    return (
        f"{args.task_name}_{args.model}_{args.data}_ft{args.features}_sl{args.seq_len}"
        f"_ll{args.label_len}_pl{args.pred_len}_dm{args.d_model}_nh{args.n_heads}"
        f"_df{args.d_ff}_seed{args.fix_seed}_epoch{args.train_epochs}"
        f"_lr{args.learning_rate}_type{args.prompt_hard_type}_hard{args.prompt_hard}"
        f"_soft{args.prompt_soft}_cross{args.is_cross}"
    )
