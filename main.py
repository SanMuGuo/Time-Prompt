import argparse
import random
from pathlib import Path

import numpy as np
import torch

from configs.dataset_configs import apply_dataset_preset, list_supported_datasets
from utils.experiment import build_setting


AVAILABLE_MODELS = ['TimePrompt']


def build_parser():
    parser = argparse.ArgumentParser(description='Time-Prompt forecasting runner')

    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--is_training', type=int, default=1)
    parser.add_argument('--model_id', type=str, default='ETTh1_96_96')
    parser.add_argument('--model', type=str, default='TimePrompt', choices=AVAILABLE_MODELS)
    parser.add_argument('--fix_seed', type=int, default=2021)

    parser.add_argument('--data', type=str, default='ETTh1', choices=list_supported_datasets())
    parser.add_argument('--root_path', type=str, default='./data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--checkpoints', type=str, default='./outputs/checkpoints/')
    parser.add_argument('--results_dir', type=str, default='./outputs/results/')
    parser.add_argument('--log_dir', type=str, default='./outputs/logs/')

    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly')
    parser.add_argument('--inverse', action='store_true', default=False)

    parser.add_argument('--enc_in', type=int, default=7)
    parser.add_argument('--dec_in', type=int, default=7)
    parser.add_argument('--c_out', type=int, default=7)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--d_model', type=int, default=32)
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='fixed')

    parser.add_argument('--top_k_hard', type=int, default=5)
    parser.add_argument('--top_k_soft', type=int, default=5)
    parser.add_argument('--prompt_hard_type', type=str, default='batch', choices=['all', 'batch', 'sample'])
    parser.add_argument('--prompt_soft', type=int, default=1)
    parser.add_argument('--prompt_hard', type=int, default=1)
    parser.add_argument('--is_cross', type=int, default=1)
    parser.add_argument('--prompt_length', type=int, default=5)
    parser.add_argument('--pool_size', type=int, default=100)
    parser.add_argument('--embedding_key', type=str, default='mean', choices=['mean', 'max', 'mean_max'])
    parser.add_argument('--key_init', type=str, default='uniform', choices=['uniform', 'zero'])
    parser.add_argument('--prompt_init', type=str, default='uniform', choices=['uniform', 'zero'])
    parser.add_argument('--prompt_share', action='store_true', default=True)

    parser.add_argument('--llm_model', type=str, default='GPT2')
    parser.add_argument('--llm_dim', type=int, default=768)
    parser.add_argument('--llm_layers', type=int, default=6)
    parser.add_argument('--llm_path', type=str, default='gpt2')

    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--pct_start', type=float, default=0.2)
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adam', 'adamw'])
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--pin_memory', action='store_true', default=False)
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--use_amp', action='store_true', default=False)
    return parser


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_paths(args):
    for key in ['root_path', 'checkpoints', 'results_dir', 'log_dir']:
        value = Path(getattr(args, key))
        setattr(args, key, value.as_posix())


def main():
    parser = build_parser()
    args = parser.parse_args()
    apply_dataset_preset(args)
    normalize_paths(args)
    set_random_seed(args.fix_seed)

    from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast

    experiment_class = Exp_Long_Term_Forecast
    setting = build_setting(args)

    if args.is_training:
        for _ in range(args.itr):
            experiment = experiment_class(args)
            print(f'>>>>>>>start training : {setting}>>>>>>>>>>>>>>>>>>>>>>>>>>')
            experiment.train(setting)
            print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
            experiment.test(setting)
    else:
        experiment = experiment_class(args)
        print(f'>>>>>>>testing : {setting}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        experiment.test(setting, test=1)


if __name__ == '__main__':
    main()
