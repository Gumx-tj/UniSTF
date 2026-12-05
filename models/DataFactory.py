import numpy as np
import torch

class GlobalSqrtLogScaler3D:
    """
    Custom data scaler applying the following transformation pipeline:
        1. Add epsilon to avoid zero values: x = x + epsilon
        2. Square root transformation: sqrt(x)
        3. Logarithmic transformation: log(sqrt(x) + 1)
        4. Global standardization to [feature_range]: (x - global_min) / (global_max - global_min)
    """

    def __init__(self, epsilon=1e-5, feature_range=(-1, 1)):
        self.epsilon = epsilon
        self.feature_range = feature_range
        self.global_min_val = None
        self.global_max_val = None
        self.global_range_val = None
        self.data_min = None
        self.data_max = None

    def fit(self, X):
        """Compute global transformation parameters."""
        X_np = X.numpy() if isinstance(X, torch.Tensor) else np.array(X)

        self.data_min = X_np.min()
        self.data_max = X_np.max()

        # Apply transformation to compute global statistics
        X_trans = self._apply_transform(X_np)
        self.global_min_val = X_trans.min()
        self.global_max_val = X_trans.max()

        # Prevent division by zero
        self.global_range_val = self.global_max_val - self.global_min_val
        if self.global_range_val == 0:
            self.global_range_val = 1.0

    def _apply_transform(self, X):
        """Apply sqrt and log transformations (preserving original shape)."""
        X_safe = X + self.epsilon
        X_sqrt = np.sqrt(X_safe)
        X_log = np.log(X_sqrt + 1)
        return X_log

    def transform(self, X):
        """Apply the full transformation pipeline."""
        if self.global_min_val is None or self.global_max_val is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")

        if isinstance(X, torch.Tensor):
            device = X.device
            X_np = X.cpu().numpy()
            return_tensor = True
        else:
            device = None
            X_np = np.array(X)
            return_tensor = False

        X_trans = self._apply_transform(X_np)

        # Standardize to [0, 1]
        X_scaled = (X_trans - self.global_min_val) / self.global_range_val

        # Scale to target feature range
        a, b = self.feature_range
        X_final = X_scaled * (b - a) + a

        if return_tensor:
            return torch.tensor(X_final, dtype=X.dtype, device=device)
        return X_final

    def inverse_transform(self, X):
        """Apply the inverse transformation pipeline."""
        if self.global_min_val is None or self.global_max_val is None:
            raise RuntimeError("Scaler not fitted. Call fit() first.")

        if isinstance(X, torch.Tensor):
            device = X.device
            X_np = X.cpu().numpy()
            return_tensor = True
        else:
            device = None
            X_np = np.array(X)
            return_tensor = False

        # Inverse scale from target range
        a, b = self.feature_range
        X_scaled = (X_np - a) / (b - a)
        X_trans = X_scaled * self.global_range_val + self.global_min_val

        # Inverse log and sqrt: exp -> square -> subtract epsilon
        X_exp = np.exp(X_trans) - 1
        X_squared = np.square(X_exp)
        X_orig = X_squared - self.epsilon

        # Ensure non-negativity
        X_orig = np.clip(X_orig, 0, None)

        if return_tensor:
            return torch.tensor(X_orig, dtype=X.dtype, device=device)
        return X_orig

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def to(self, device):
        """API compatibility."""
        return self


def data_load_single(domain_choice, few_ratio, data_all_path, batch_size=24, len_his=6, len_pre=6,
                     train_percent=0.85, val_percent=0.07, seed=33):
    """Load and preprocess data for a single domain (e.g., a specific activity type)."""
    data_all_class = np.load(data_all_path, allow_pickle=True).item()
    data_id_list = list(data_all_class.keys())

    # Filter data indices matching the requested domain choice
    data_idx = [idx for idx in data_id_list if idx[-1] in domain_choice]
    # constructing variable-channel domain data
    data_choice_value = [data_all_class[i] for i in data_idx]

    # Load exogenous data (time, POI, mask)
    data_time = torch.tensor(data_all_class['time_seq'])
    data_poi = torch.tensor(data_all_class['gd_poi'])
    max_time_values, _ = torch.max(data_time, dim=0)

    data_all = torch.tensor(np.stack(data_choice_value, axis=1))
    if len(data_all.shape) == 3:
        data_all = data_all.unsqueeze(1)

    all_seq_len, C, H, W = data_all.shape
    # Calculate split lengths
    len_train = int(all_seq_len * train_percent)
    len_val = int(all_seq_len * val_percent)
    len_test = all_seq_len - len_train - len_val

    # Split into train/val/test sets (C, T, H, W)
    X_train = data_all[:len_train].permute(1, 0, 2, 3)
    X_val = data_all[len_train:len_train + len_val].permute(1, 0, 2, 3)
    X_test = data_all[len_train + len_val:].permute(1, 0, 2, 3)

    X_train_ts = data_time[:len_train]
    X_val_ts = data_time[len_train:len_train + len_val]
    X_test_ts = data_time[len_train + len_val:]

    # Normalize POI data
    scaler_poi = GlobalSqrtLogScaler3D()
    data_poi = scaler_poi.fit_transform(data_poi)
    input_len = len_his+len_pre
    # Construct sequences
    data_train = [[X_train[:, i:(i + input_len)], X_train_ts[i:(i + input_len)], max_time_values] for i in
                  range(len_train-input_len+1)]
    data_val = [[X_val[:, i:(i + input_len)], X_val_ts[i:(i + input_len)], max_time_values] for i in range(len_val-input_len+1)]
    data_test = [[X_test[:, i:(i + input_len)], X_test_ts[i:(i + input_len)], max_time_values] for i in range(len_test-input_len+1)]
    # Apply few-shot sampling if ratio < 1
    if few_ratio < 1:
        data_train = data_train[:int(len(data_train) * few_ratio)]

    # Setup DataLoader with seeded random sampler for training
    generator = torch.Generator().manual_seed(seed)
    data_train = torch.utils.data.DataLoader(
        data_train, num_workers=0, batch_size=batch_size, shuffle=False,
        sampler=torch.utils.data.RandomSampler(data_train, generator=generator)
    )
    data_val = torch.utils.data.DataLoader(data_val,num_workers=0, batch_size=batch_size, shuffle=False)
    data_test = torch.utils.data.DataLoader(data_test,num_workers=0, batch_size=batch_size, shuffle=False)

    return data_train, data_val, data_test, data_poi


def data_provider(data_all_path, zero_few_domain={'O': 1, 'D': 1, 'S': 1}, batch_size=24, len_his=6, len_pre=6,
                  train_percent=0.9, val_percent=0.06, turn_rate=0.15):
    """Provider for processing multiple domains within a single dataset file."""
    train_data_all, test_data_all, val_data_all = [], [], []
    poi_norm_city= {}
    data_name_idx = data_all_path[:-4] # domain name index
    data_all_class = np.load('../dataset/'+data_all_path, allow_pickle=True).item()
    data_id_list = [i[-1] for i in list(data_all_class.keys())]

    for domain_choice, few_ratio in list(zero_few_domain.items()):
        if domain_choice in data_id_list and few_ratio != 0:
            train_data, val_data, test_data, poi_norm = data_load_single(
                domain_choice, few_ratio, data_all_path, batch_size, len_his, len_pre, train_percent, val_percent
            )
            dataset_name = data_name_idx + '_' + ''.join(list(domain_choice)) # instance domain
            train_data_all.append([dataset_name, train_data])
            test_data_all.append([dataset_name, test_data])
            val_data_all.append([dataset_name, val_data])

    poi_norm_city[data_name_idx] = poi_norm

    # Split training data into main training and turn (held-out) data
    train_data_return, turn_data_return = [], []
    for name, data in train_data_all:

        domain_list = [(name, i) for i in data]
        turn_data_len = int(turn_rate * len(domain_list))
        trian_list = domain_list[:-turn_data_len]
        turn_list = domain_list[-turn_data_len:]

        train_data_return.extend(trian_list)
        turn_data_return.extend(turn_list)

    return train_data_return, turn_data_return, test_data_all, val_data_all, poi_norm_city


def data_load_main(dataset_list, zero_few_domain={'O': 1, 'D': 1, 'S': 1}, batch_size=4, len_his=6, len_pre=2,
                   train_percent=0.85, val_percent=0.1, turn_rate=0.3,few_shot_ratio= 0.15):
    """Main factory function to load and aggregate data across multiple dataset files."""
    train_data_all, turn_data_all, test_data_all, val_data_all = [], [], [], []
    poi_norm_citys = {}

    # Datasets designated for few-shot evaluation
    few_shot_datasets = ['NYC21_15min_IoQHm.npy', 'TJ22_30min_QHm.npy'] # Optional few-shot domain

    for dataset_name in dataset_list: # domain file list
        train_data, turn_data, test_data, val_data, poi_norm = data_provider(
            dataset_name, zero_few_domain, batch_size, len_his, len_pre, train_percent, val_percent, turn_rate
        )

        if dataset_name not in few_shot_datasets:
            train_data_all.extend(train_data)
            turn_data_all.extend(turn_data)
        else:
            # Apply specific few-shot ratio for designated evaluation datasets
            turn_data_all.extend(turn_data[:int(np.ceil(few_shot_ratio * len(turn_data)))])
            turn_data_all.extend(train_data[-int(np.ceil(few_shot_ratio * len(train_data))):])

        test_data_all.extend(test_data)
        val_data_all.extend(val_data)
        poi_norm_citys.update(poi_norm)

    return train_data_all, turn_data_all, test_data_all, val_data_all, poi_norm_citys