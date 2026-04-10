import torch
from torch.utils.data import DataLoader

from data_provider.data_loader import Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute


DATASETS = {
    'ETTh1': Dataset_ETT_hour,
    'ETTh2': Dataset_ETT_hour,
    'ETTm1': Dataset_ETT_minute,
    'ETTm2': Dataset_ETT_minute,
    'ECL': Dataset_Custom,
    'traffic': Dataset_Custom,
    'weather': Dataset_Custom,
    'ILI': Dataset_Custom,
    'exchange_rate': Dataset_Custom,
    'chinaCarbon': Dataset_Custom,
    'worldCarbon': Dataset_Custom,
    'munichCarbon': Dataset_Custom,
}


def _build_loader(dataset, args, flag):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=flag == 'train',
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=bool(args.pin_memory and torch.cuda.is_available()),
    )


def data_provider(args, flag):
    dataset_cls = DATASETS[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    dataset = dataset_cls(
        args=args,
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        seasonal_patterns=args.seasonal_patterns,
    )
    print(flag, len(dataset))
    return dataset, _build_loader(dataset, args, flag)
