"""Обучение, оценка и построение ответа."""

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl

from ranking import CACHE, matrix, lightgbm_fit, catboost_fit

KEY = ["search_id", "item_id"]


def individual_scores(model_name, train, gt, days, frames):
    # Первые 220 признаков не требуют сопоставления текстов разных запросов.
    if not model_name.endswith("rel"):
        columns = train.columns[: train.columns.index("variants")]
        train = train.select(columns)
        frames = [f.select(columns) for f in frames]
    if model_name == "cat":
        model = catboost_fit(
            train,
            gt,
            "Logloss",
            steps=390,
            params={"leaf_estimation_iterations": 2, "thread_count": 6},
        )
        return [
            model.predict(v.to_numpy(), prediction_type="RawFormulaVal", thread_count=6)
            for v in frames
        ]
    if model_name == "recent":
        # В дни 3 и 4 распределение pctr ближе к тесту.
        model = lightgbm_fit(
            train,
            gt,
            "binary",
            seed=185,
            steps=240,
            params={"num_leaves": 24, "feature_fraction": 0.67},
            day_weight=np.where(days >= 3, 3, 1),
        )
    elif model_name == "small":
        model = lightgbm_fit(train, gt, "softmax", steps=300, params={"num_leaves": 9})
    elif model_name == "bigrel":
        model = lightgbm_fit(train, gt, "softmax", steps=300, params={"num_leaves": 31})
    else:
        raise ValueError(model_name)
    return [model.predict(v.to_numpy(), raw_score=True, num_threads=8) for v in frames]


def run(validate, models):
    train, gt, rt = matrix([0, 1, 2, 3] if validate else [0, 1, 2, 3, 4])
    if validate:
        val, gv, rv = matrix([4])
        sparse, _, rs = matrix([4], subset=True)
        assert rv.equals(rs)
        print("pctr", gv.ndcg(val["pctr"].to_numpy()).mean(), flush=True)
        frames = [val, sparse]
    else:
        test, _, _ = matrix([8, 9, 10, 11, 12])
        frames = [test]
    print("Обучение", train.shape, "Прогноз", frames[0].shape, flush=True)
    total = []
    for name in models:
        scores = individual_scores(name, train, gt, rt["day"].to_numpy(), frames)
        if validate:
            print(name, [float(gv.ndcg(s).mean()) for s in scores], flush=True)
        else:
            assert np.isfinite(scores[0]).all()
            np.save(CACHE / f"test_{name}.npy", scores[0])
            print(name, "готово", flush=True)
        total.append(scores)
    if validate:
        print("Ансамбль", [float(gv.ndcg(s).mean()) for s in np.mean(total, axis=0)])


MODELS = ["cat", "small", "recent", "bigrel"]


def check_packed(data, output):
    """Проверка результата без импорта кода упаковщика."""
    import base64
    import zlib

    header, fingerprint, encoded = (output / "submission-top10.txt").read_text("ascii").splitlines()
    sample = (data / "packed_sample_submission.csv").read_text("ascii").splitlines()
    if header != "BOOTCAMP-TOP10-1" or fingerprint != sample[1]:
        raise ValueError("Версия или набор тестовых пар отличается от образца")
    base = pl.read_csv(output / "submission.csv").sort(KEY)
    groups = base.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    dtype = "u1" if groups.max() <= 256 else "<u2" if groups.max() <= 65536 else "<u4"
    positions = np.frombuffer(
        zlib.decompress(base64.b64decode(encoded, validate=True)), dtype=dtype
    )
    values = base["score"].to_numpy()
    expected = np.concatenate(
        [
            np.argsort(-scores, kind="stable")[:10]
            for scores in np.split(values, np.cumsum(groups)[:-1])
        ]
    )
    if not np.array_equal(positions, expected):
        raise ValueError("Не совпадают позиции в упакованном ответе и CSV")
    print(f"Проверено {len(values)} пар, {len(groups)} выдач, {len(positions)} позиций")


def export(data, output):
    output.mkdir(exist_ok=True, parents=True)
    packed = output / "submission-top10.txt"
    if packed.exists():
        raise FileExistsError(f"{packed} уже существует. Выберите другую папку с --output.")
    scores = np.mean([np.load(CACHE / f"test_{name}.npy") for name in MODELS], axis=0)
    test = pl.read_parquet(CACHE / "test.parquet", columns=KEY)
    sample = pl.read_csv(data / "sample_submission.csv", columns=KEY)
    if not (test.equals(sample) and len(scores) == len(test) and np.isfinite(scores).all()):
        raise ValueError("Проверьте пары теста, шаблон и конечность прогнозов")
    submission = output / "submission.csv"
    sample.with_columns(pl.Series("score", scores)).write_csv(submission)
    subprocess.run(
        [
            sys.executable,
            str(data / "pack_submission.py"),
            str(submission),
            "--candidates",
            str(data / "test.csv.gz"),
            "--output",
            str(packed),
        ],
        check=True,
    )
    check_packed(data, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("."))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        check_packed(args.data, args.output)
    elif args.validate:
        run(True, MODELS)
    else:
        if (args.output / "submission-top10.txt").exists():
            parser.error("Файл ответа уже существует. Выберите другую папку с --output.")
        run(False, MODELS)
        export(args.data, args.output)
