import os

import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.timefeatures import time_features


class Dataset_ETT_hour(Dataset):
    def __init__(
        self,
        args,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='ETTh1.csv',
        target='OT',
        scale=True,
        timeenc=0,
        freq='h',
        seasonal_patterns=None,
    ):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size or [96, 48, 96]
        assert flag in ['train', 'test', 'val']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        df_data = _select_feature_frame(df_raw, self.features, self.target)
        data = _scale_frame(df_data, self.scale, self.scaler, border1s[0], border2s[0])
        self.data_stamp = _build_time_stamp(df_raw[['date']][border1:border2], self.timeenc, self.freq)
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        return _slice_window(self.data_x, self.data_y, self.data_stamp, index, self.seq_len, self.label_len, self.pred_len)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(
        self,
        args,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='ETTm1.csv',
        target='OT',
        scale=True,
        timeenc=0,
        freq='t',
        seasonal_patterns=None,
    ):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size or [96, 48, 96]
        assert flag in ['train', 'test', 'val']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        df_data = _select_feature_frame(df_raw, self.features, self.target)
        data = _scale_frame(df_data, self.scale, self.scaler, border1s[0], border2s[0])
        self.data_stamp = _build_time_stamp(df_raw[['date']][border1:border2], self.timeenc, self.freq)
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        return _slice_window(self.data_x, self.data_y, self.data_stamp, index, self.seq_len, self.label_len, self.pred_len)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(
        self,
        args,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='custom.csv',
        target='OT',
        scale=True,
        timeenc=0,
        freq='h',
        seasonal_patterns=None,
    ):
        self.args = args
        self.seq_len, self.label_len, self.pred_len = size or [96, 48, 96]
        assert flag in ['train', 'test', 'val']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_val = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_val, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        df_data = _select_feature_frame(df_raw, self.features, self.target)
        data = _scale_frame(df_data, self.scale, self.scaler, border1s[0], border2s[0])
        self.data_stamp = _build_time_stamp(df_raw[['date']][border1:border2], self.timeenc, self.freq)
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

    def __getitem__(self, index):
        return _slice_window(self.data_x, self.data_y, self.data_stamp, index, self.seq_len, self.label_len, self.pred_len)

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


def _select_feature_frame(df_raw, features, target):
    if features in ['M', 'MS']:
        return df_raw[df_raw.columns[1:]]
    return df_raw[[target]]


def _scale_frame(df_data, use_scale, scaler, train_start, train_end):
    if not use_scale:
        return df_data.values
    scaler.fit(df_data[train_start:train_end].values)
    return scaler.transform(df_data.values)


def _build_time_stamp(df_stamp, timeenc, freq):
    df_stamp = df_stamp.copy()
    df_stamp['date'] = pd.to_datetime(df_stamp['date'])
    if timeenc == 1:
        return time_features(pd.to_datetime(df_stamp['date'].values), freq=freq).transpose(1, 0)

    df_stamp['month'] = df_stamp['date'].apply(lambda row: row.month)
    df_stamp['day'] = df_stamp['date'].apply(lambda row: row.day)
    df_stamp['weekday'] = df_stamp['date'].apply(lambda row: row.weekday())
    df_stamp['hour'] = df_stamp['date'].apply(lambda row: row.hour)
    df_stamp['minute'] = df_stamp['date'].apply(lambda row: row.minute)
    if freq == 't':
        df_stamp['minute'] = df_stamp['minute'] // 15
    return df_stamp.drop(['date'], axis=1).values


def _slice_window(data_x, data_y, data_stamp, index, seq_len, label_len, pred_len):
    s_begin = index
    s_end = s_begin + seq_len
    r_begin = s_end - label_len
    r_end = r_begin + label_len + pred_len
    seq_x = data_x[s_begin:s_end]
    seq_y = data_y[r_begin:r_end]
    seq_x_mark = data_stamp[s_begin:s_end]
    seq_y_mark = data_stamp[r_begin:r_end]
    return seq_x, seq_y, seq_x_mark, seq_y_mark
