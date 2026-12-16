"""Сходство с другими запросами в той же категории в течение дня."""

import polars as pl
from polars import col as c


def related_features(raw):
    def tokens(col):
        return (
            c(col)
            .str.to_lowercase()
            .fill_null("")
            .str.replace_all("ё", "е")
            .str.extract_all("[а-яa-z]+|[0-9]+")
            .list.eval(pl.element().str.slice(0, 5))
            .list.unique()
            .list.sort()
        )

    g = "search_id"
    # Группировка приближённая. При нулевой истории не объединяем разные запросы.
    k = (
        pl.when(c("user_views_7d") > 0)
        .then(pl.struct("category", "location_id", "user_views_7d", "day").hash())
        .otherwise(c(g).hash())
    )
    a = raw.select(
        g,
        "index",
        "user_item_views_7d",
        "price",
        k.alias("group"),
        tokens("query").alias("q"),
        tokens("title").alias("t"),
        c("user_logcat_hours_since_view").min().over(g).alias("hour"),
    )
    qs = a.unique(g, maintain_order=True).select(g, "group", "hour", "q")
    other = qs.join(qs, on="group", suffix="_alt").filter(c("q") != c("q_alt"))
    other = other.with_columns(
        delta=c("hour_alt") - c("hour"), shared=c("q").list.set_intersection("q_alt").list.len()
    )
    other = other.with_columns(
        add=c("q_alt").list.set_difference("q"),
        both=c("q_alt").list.set_intersection("q"),
    )

    def flatten(name, condition=None):
        seq = c(name) if condition is None else c(name).filter(condition)
        return seq.list.explode(keep_nulls=False, empty_as_null=False).unique().drop_nulls()

    others = other.group_by(g).agg(
        alt=flatten("add"),
        common=flatten("both"),
        refined=flatten("add", c("shared") > 0),
        later=flatten("add", c("delta") > 0),
        earlier=flatten("add", c("delta") < 0),
        close=flatten("add", c("delta").abs() < 0.5),
        variants=c("q_alt").n_unique(),
    )
    seen = (
        a.filter(c("user_item_views_7d") > 0)
        .group_by("group")
        .agg(past=flatten("t"), past_price=c("price").median())
    )
    b = a.join(others, on=g, how="left", maintain_order="left").join(
        seen, on="group", how="left", maintain_order="left"
    )
    b = b.with_columns(past=c("past").list.set_difference("q"))

    def overlap(name):
        return c("t").list.set_intersection(name).list.len().cast(pl.Float32)

    return b.select(
        "index",
        "variants",
        *[
            overlap(x).alias(x + "_match")
            for x in ["alt", "common", "refined", "earlier", "later", "close", "past"]
        ],
        alt_total=c("alt").list.len(),
        alt_share=overlap("alt") / (1 + c("t").list.len()),
        plus_share=overlap("refined") / (1 + c("refined").list.len()),
        difference=overlap("alt") - overlap("alt").mean().over(g),
        near_seen=(c("price").log1p() - c("past_price").log1p()).abs(),
    ).select(pl.all().exclude("index").cast(pl.Float32))


def generate():
    from ranking import CACHE

    for name in ["train", "test"]:
        raw = pl.read_parquet(CACHE / (name + ".parquet")).with_row_index()
        for day in sorted(raw["day"].unique()):
            day_df = raw.filter(c("day") == day)
            related_features(day_df).write_parquet(CACHE / f"related_day{day}.parquet")
            if day == 4:
                parts = day_df.with_columns(fold=c("search_id").hash().mod(3)).partition_by(
                    "fold", include_key=False
                )
                pl.concat([p.select("index").hstack(related_features(p)) for p in parts]).sort(
                    "index"
                ).drop("index").write_parquet(CACHE / f"related_part{day}.parquet")
            print(day, flush=True)


if __name__ == "__main__":
    generate()
