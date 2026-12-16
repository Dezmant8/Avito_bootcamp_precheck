"""Подготовка числовых признаков. Все агрегаты вычисляются без target."""

import argparse
from pathlib import Path

import polars as pl
from polars import col as c

from text_features import make_text
from context_features import extra
from related import generate

CACHE = Path(".cache")
KEY = ["search_id", "item_id"]
G = "search_id"


def load_raw(data, split):
    path = CACHE / (split + ".parquet")
    if not path.exists():
        a = pl.read_csv(
            data / (split + ".csv.gz"),
            infer_schema_length=10000,
            schema_overrides={
                "price": pl.Float64,
                "user_logcat_median_view_price_7d": pl.Float64,
                "query": pl.String,
                "title": pl.String,
            },
        )
        a.sort(KEY).write_parquet(path)
    a = pl.read_parquet(path)
    # Стабильная сортировка по прогнозу сохранит нужный порядок при равенстве скоров.
    assert a[G].is_sorted() and a.select(c("item_id").is_sorted().over(G).all()).item()
    return a


def features(a):
    s = c("pctr")
    p = c("price")
    age = c("item_age_days")
    lp = p.log1p()
    la = age.log1p()
    pv = c("price_vs_user_logcat_median_7d")
    a = a.with_columns(
        n=pl.len().over(G),
        query=c("query").str.to_lowercase().fill_null(""),
        title=c("title").str.to_lowercase().fill_null(""),
        pm=s.mean().over(G),
        ps=s.std().over(G),
        pmed=s.median().over(G),
        pmin=s.min().over(G),
        pmax=s.max().over(G),
        pr=s.rank("average", descending=True).over(G),
        price_med=lp.median().over(G),
        price_std=lp.std().over(G),
        age_med=la.median().over(G),
        age_std=la.std().over(G),
        hist_diff=pv.abs(),
        viewed=c("user_item_views_7d").gt(0),
        since=c("user_logcat_hours_since_view").min().over(G),
        session=pl.struct("day", "location_id", "user_views_7d", "user_known").hash(),
    )
    a = a.with_columns(
        page=pl.struct("session", "query").hash(),
        p_rel=s - c("pm"),
        p_z=(s - c("pm")) / (c("ps") + 0.0001),
        p_med_rel=s - c("pmed"),
        p_top=s - c("pmax"),
        p_ratio=s / (c("pm") + 0.001),
        p_pct=c("pr") / c("n"),
        p_range=c("pmax") - c("pmin"),
        price_rel=lp - c("price_med"),
        price_rank=p.rank().over(G) / c("n"),
        price_near=(lp - c("price_med")).abs(),
        price_z=(lp - c("price_med")) / (c("price_std") + 0.01),
        price_user_gap=(c("user_logcat_median_view_price_7d").log1p() - c("price_med")),
        price_mod10=p % 10,
        price_mod100=p % 100,
        price_dups=pl.len().over(G, "price"),
        price_round=(p % 1000 == 0).cast(pl.Int8),
        age_rel=la - c("age_med"),
        age_rank=age.rank().over(G) / c("n"),
        age_min=la - la.min().over(G),
        viewed_sum=c("viewed").sum().over(G),
        hist_rank=c("hist_diff").rank().over(G) / c("n"),
        view_share=c("user_item_views_7d") / (c("user_logcat_views_7d") + 1),
        view_time_diff=c("user_item_hours_since_view") - c("user_logcat_hours_since_view"),
        cat_views_rank=c("user_logcat_views_7d").rank().over(G) / c("n"),
        cat_share=pl.len().over(G, "user_logcat_views_7d") / c("n"),
        query_freq=pl.len().over("query"),
        title_freq=pl.len().over("title"),
        item_freq=pl.len().over("item_id"),
        title_price_freq=pl.len().over("title", "price"),
        title_med=lp.median().over("title"),
        # Названия услуг и комплектующих часто похожи на название самого товара.
        accessory=c("title").str.contains(
            r"\b(для|под|от|к|на|аналог|копия|реплика|запчасти|запчастей|вместо)\b"
        ),
        service=c("title").str.contains(
            r"ремонт|скуп|выкуп|прокат|аренд|обмен|куплю|доставк|рассроч|лизинг"
        ),
        cheap=c("title").str.contains(r"распродаж|бесплат|срочн|даром|скидк|отдам|акци"),
        new=c("title").str.contains(r"\bнов(ый|ая|ые|ое|ых|ого|ая|ую)\b"),
        used=c("title").str.contains(r"\b(б/у|бу|б у|оригинал|идеал)\b"),
    )
    a = a.with_columns(
        pp=lp - c("title_med"),
        n_page=pl.len().over("page"),
        n_session=pl.len().over("session"),
        page_count=pl.len().over("page", "item_id"),
        session_count=pl.len().over("session", "item_id"),
        session_qs=c("query").n_unique().over("session", "item_id"),
        order_item=age.rank().over("page", "item_id"),
        p_session=s - s.mean().over("session", "item_id"),
        p_change=s - s.mean().over("page", "item_id"),
        p_other=c("p_z").mean().over("page", "item_id") - c("p_z"),
        page_order=c("since") - c("since").min().over("page"),
        page_price=lp - lp.median().over("page"),
        item_order=age.rank().over("session", "item_id"),
        item_age_spread=age.max().over("session", "item_id") - age.min().over("session", "item_id"),
    )
    a = a.with_columns(
        page_share=(c("page_count") > 1).mean().over(G),
        page_before=(c("order_item") > 1).mean().over(G),
        page_after=(c("order_item") < c("page_count")).mean().over(G),
        query_share=(c("session_qs") > 1).mean().over(G),
        n_next=c("page_count") - c("order_item"),
        n_prev=c("order_item") - 1,
        title_ratio=c("tchars") / (c("qchars") + 1),
        title_extra=c("twords") - c("matched_words"),
        title_digit_share=c("tnum") / (c("twords") + 1),
    )
    metrics = [
        "tchars",
        "title_common",
        "token_sort",
        "word_recall",
        "number_recall",
        "similarity",
        "char_recall",
        "best_word_avg",
        "stem_recall",
        "partial_similarity",
        "trans_similarity",
        "title_freq",
        "page_count",
        "item_freq",
        "title_max_sim",
    ]
    a = a.with_columns(
        *[(c(x) - c(x).mean().over(G)).alias(x + "_diff") for x in metrics],
        *[(c(x).rank().over(G) / c("n")).alias(x + "_rank") for x in metrics[:8]],
        *[
            c(x).mean().over(G).alias(x + "_avg")
            for x in ["tchars", "similarity", "word_recall", "best_word_avg"]
        ],
    )
    a = a.hstack(extra(a))
    drop = KEY + ["query", "title", "target", "session", "page", "day"]
    return a.drop(drop, strict=False).select(pl.all().cast(pl.Float32))


def prepare(data, split, jobs):
    a = load_raw(data, split)
    path = CACHE / (split + ".text.parquet")
    if not path.exists():
        make_text(a, jobs).write_parquet(path)
    a = a.hstack(pl.read_parquet(path))
    # Агрегаты в рамках дня не смешивают проверочные и обучающие дни.
    a = a.with_row_index()
    for day in sorted(a["day"].unique()):
        b = a.filter(c("day") == day)
        if day == 4:
            # Три независимые части имитируют меньшую плотность показов в тесте.
            partitions = b.with_columns(fold=c("search_id").hash().mod(3)).partition_by(
                "fold", include_key=False
            )
            smaller = [
                part.select("index").hstack(features(part.drop("index"))) for part in partitions
            ]
            pl.concat(smaller).sort("index").write_parquet(CACHE / f"part{day}.parquet")
        f = features(b.drop("index"))
        print(day, f.shape, flush=True)
        b.select("index").hstack(f).write_parquet(CACHE / f"day{day}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    for name in ["train", "test"]:
        prepare(args.data, name, args.jobs)
    generate()
