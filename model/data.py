"""
Data loading for the MoocRadar dataset.

Reads the pre-processed MoocRadar interaction file, groups the interactions
by student, splits them into training / validation sets, and wraps them into
PyTorch DataLoaders that yield fixed-length sequences for the KT model.

The dataset CSV location is configured in config.DataConfig.dataset_csv.
"""

import gc
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class ReTraceKT_Dataset(Dataset):
    """
    Fixed-length-sequence dataset built from per-student interaction records.

    Each sample is a tuple (question_ids, answers, concept_ids). Sequences
    longer than `max_seq` are cut into non-overlapping chunks of `max_seq`;
    shorter sequences (with more than 10 interactions) are kept and padded.
    """

    def __init__(self, group, max_seq):
        self.samples = group
        self.max_seq = max_seq
        self.data = []

        for que, ans, exe_cat in self.samples:
            if len(que) >= self.max_seq:
                self.data.extend([
                    (que[l:l + self.max_seq], ans[l:l + self.max_seq], exe_cat[l:l + self.max_seq])
                    for l in range(len(que)) if l % self.max_seq == 0
                ])
            elif len(que) < self.max_seq and len(que) > 10:
                self.data.append((que, ans, exe_cat))
            else:
                continue

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        content_ids, answered_correctly, exe_category = self.data[idx]
        seq_len = len(content_ids)

        q_ids = np.zeros(self.max_seq, dtype=int)
        ans = np.zeros(self.max_seq, dtype=int)
        exe_cat = np.zeros(self.max_seq, dtype=int)

        # Keep the most recent interactions; left-pad short sequences with 0.
        if seq_len >= self.max_seq:
            q_ids[:] = content_ids[-self.max_seq:]
            ans[:] = answered_correctly[-self.max_seq:]
            exe_cat[:] = exe_category[-self.max_seq:]
        else:
            q_ids[-seq_len:] = content_ids
            ans[-seq_len:] = answered_correctly
            exe_cat[-seq_len:] = exe_category

        # The prediction target is the response to the *next* question.
        target_qids = q_ids[1:]
        label = ans[1:]

        # Model inputs (next-question prediction setup):
        #   input_ids    : the question ids to predict on,   q_ids[1:]
        #   input_cat    : their concept ids,                exe_cat[1:]
        #   input_master : the previous responses,           ans[:-1]
        input_ids = q_ids[1:].copy()
        input_cat = exe_cat[1:].copy()
        input_master = ans[:-1].copy()

        inputs = {"input_ids": input_ids, "input_cat": input_cat, "input_master": input_master}

        return inputs, target_qids, label


def build_dataloaders(cfg):
    """
    Build the training and validation DataLoaders for the MoocRadar dataset.

    Args:
        cfg : a config.DataConfig instance

    Returns:
        (train_loader, val_loader)
    """
    dtypes = {'user_id': 'int64', 'problem_id': 'int64', 'is_correct': 'int64', 'skill_id': 'int64'}
    print("loading MoocRadar data.....")
    train_df = pd.read_csv(cfg.dataset_csv, usecols=[2, 1, 3, 7], dtype=dtypes, nrows=cfg.nrows)
    print("shape of dataframe :", train_df.shape)

    problems = train_df.problem_id.unique()
    n_problems = len(problems)
    n_skills = len(train_df.skill_id.unique())
    print("no. of problems :", n_problems)
    print("no. of skills: ", n_skills)

    # Group the interactions by student.
    print("Grouping users...")
    group = train_df[["user_id", "problem_id", "is_correct", "skill_id"]] \
        .groupby("user_id") \
        .apply(lambda r: (r.problem_id.values, r.is_correct.values, r.skill_id.values))
    del train_df
    gc.collect()

    print("splitting")
    train, val = train_test_split(group, test_size=cfg.val_ratio)
    print("train size:", train.shape, "validation size:", val.shape)

    train_dataset = ReTraceKT_Dataset(train.values, max_seq=cfg.max_seq)
    val_dataset = ReTraceKT_Dataset(val.values, max_seq=cfg.max_seq)
    train_loader = DataLoader(train_dataset,
                              batch_size=cfg.batch_size,
                              num_workers=cfg.num_workers,
                              shuffle=False,
                              drop_last=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=cfg.batch_size,
                            num_workers=cfg.num_workers,
                            shuffle=False,
                            drop_last=True)
    del train_dataset, val_dataset
    gc.collect()
    return train_loader, val_loader
