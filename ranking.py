"""Оценка и обучение с группировкой по поисковым выдачам."""

import os
from pathlib import Path

import numpy as np
import polars as pl

CACHE = Path(".cache")
os.environ.setdefault("MPLCONFIGDIR", str(CACHE.resolve()))
os.environ.setdefault("OMP_NUM_THREADS", "8")


class Groups:
    def __init__(self, sizes, target):
        self.sizes = np.asarray(sizes, dtype=np.int32)
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.row_group = np.repeat(np.arange(len(sizes)), sizes)
        self.within = np.arange(len(target)) - self.starts[self.row_group]
        self.discount = np.where(self.within < 10, 1 / np.log2(2 + self.within), 0)
        self.y = np.array(target, dtype=np.float64)
        self.idcg = self.dcg(self.y)
        self.active = self.idcg > 0
        self.weight = 1 / np.maximum(1, self.idcg)[self.row_group]

    def dcg(self, score):
        # Строки в группе уже отсортированы по item_id.
        indices = np.lexsort((-np.asarray(score, dtype=np.float64), self.row_group))
        return np.add.reduceat(self.y[indices] * self.discount, self.starts)

    def ndcg(self, score):
        return self.dcg(score)[self.active] / self.idcg[self.active]

    def softmax_loss(self, contact=3):
        # Распределяем вероятность между объявлениями одной выдачи.
        # Деление на идеальный DCG ограничивает влияние выдач с множеством действий.
        gain = np.where(self.y == 3, contact, self.y) * self.weight
        total = np.add.reduceat(gain, self.starts)

        def loss(pred, dataset):
            exp = np.exp(pred - np.maximum.reduceat(pred, self.starts)[self.row_group])
            prob = exp / np.add.reduceat(exp, self.starts)[self.row_group]
            estimate = prob * total[self.row_group]
            return estimate - gain, np.maximum(1e-8, estimate * (1 - prob))

        return loss


def matrix(days, active_only=True, subset=False, related=True):
    split = "train" if max(days) < 8 else "test"
    raw = pl.read_parquet(
        CACHE / (split + ".parquet"),
        columns=["search_id", "day"] + (["target"] if split == "train" else []),
    ).with_row_index()
    raw = raw.filter(pl.col("day").is_in(days))
    if split == "test":
        raw = raw.with_columns(target=pl.lit(0))
    elif active_only:
        raw = raw.filter(pl.col("target").max().over("search_id") > 0)
    # Объединяем дни в том же порядке, что и в исходном CSV.
    frames = []
    for d in days:
        prefix = "part" if subset else "day"
        b = pl.read_parquet(CACHE / f"{prefix}{d}.parquet")
        if related:
            b = b.hstack(pl.read_parquet(CACHE / f"related_{prefix}{d}.parquet"))
        if split == "train" and active_only:
            b = b.join(raw.select("index"), on="index", how="semi")
        frames.append(b)
    data = pl.concat(frames).sort("index")
    assert data["index"].equals(raw["index"])
    sizes = raw.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    return data.drop("index"), Groups(sizes, raw["target"].to_numpy()), raw


def lightgbm_fit(
    df, g, objective="softmax", seed=27, steps=140, contact=3, params=None, day_weight=1
):
    import lightgbm as lgb

    options = dict(
        learning_rate=0.07,
        num_leaves=18,
        max_bin=100,
        min_data_in_leaf=450,
        min_sum_hessian_in_leaf=10,
        lambda_l2=10,
        feature_fraction=0.8,
        seed=seed,
        verbosity=-1,
        metric="None",
        num_threads=8,
        force_col_wise=True,
    )
    label = g.y
    weight = None
    if objective == "softmax":
        options["objective"] = g.softmax_loss(contact)
    elif objective == "lambdarank":
        options.update(objective=objective, label_gain=[0, 1, 2, 3], lambdarank_truncation_level=12)
    elif objective == "binary":
        options.update(objective="binary")
        label = (g.y > 0).astype(np.int32)
        weight = g.weight * day_weight * np.where(g.y == 3, contact, 1)
    else:
        raise ValueError(objective)
    options.update(params or {})
    train = lgb.Dataset(
        df.to_numpy(), label=label, group=g.sizes, weight=weight, feature_name=df.columns
    )
    return lgb.train(options, train, num_boost_round=steps)


def catboost_fit(df, g, objective="QuerySoftMax", seed=42, steps=330, params=None):
    import catboost as cb

    config = dict(
        loss_function=objective,
        depth=6,
        learning_rate=0.105,
        iterations=steps,
        l2_leaf_reg=6,
        random_seed=seed,
        thread_count=8,
        border_count=90,
        verbose=False,
        allow_writing_files=False,
    )
    config.update(params or {})
    if objective == "Logloss":
        pool = cb.Pool(
            df.to_numpy(),
            label=(g.y > 0).astype(int),
            weight=np.where(g.y == 3, 2.4, 1) * g.weight,
            feature_names=df.columns,
        )
    else:
        pool = cb.Pool(
            df.to_numpy(), label=g.y * g.weight, group_id=g.row_group, feature_names=df.columns
        )
    return cb.CatBoost(config).fit(pool)
