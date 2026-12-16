"""Дополнительные признаки по неразмеченным кандидатам одного дня."""

import polars as pl
from polars import col as c


def pair_features(a):
    # Сопоставляем соседние по возрасту показы в похожих выдачах.
    # Возраст измерен в момент показа и для одного item_id растёт со временем.
    cols = [
        "search_id",
        "pctr",
        "price",
        "item_age_days",
        "since",
        "query",
        "p_z",
        "page",
        "item_id",
        "session",
    ]
    b = a.select(cols).with_row_index("row").sort(["session", "item_id", "item_age_days", "since"])
    b = b.with_columns(
        same=((c("session") == c("session").shift(-1)) & (c("item_id") == c("item_id").shift(-1))),
        second=c("row").shift(-1),
        delta=c("pctr").shift(-1) - c("pctr"),
        dz=c("p_z").shift(-1) - c("p_z"),
        pair=pl.struct(c("search_id"), c("search_id").shift(-1).alias("other")).hash(),
        new_query=c("page") != c("page").shift(-1),
        gap=(c("item_age_days").shift(-1) - c("item_age_days")) * 86400,
        clock_gap=(c("since").shift(-1) - c("since")) * 3600,
        p_other_side=c("pctr").shift(-1),
    ).filter(c("same"))
    b = (
        b.with_columns(
            overlap=pl.len().over("pair"),
            offset=c("delta").median().over("pair"),
            delta_std=c("delta").std().over("pair"),
            p_gap=c("gap").median().over("pair"),
            rel_delta=(c("delta") / (0.01 + c("pctr"))),
            pair_rank=c("delta").rank(descending=True).over("pair"),
            centered=c("pctr") - c("pctr").mean().over("pair"),
            diff=c("delta") - c("delta").mean().over("pair"),
        )
        .with_columns(
            dev=c("delta") - c("offset"),
            mad=(c("delta") - c("offset")).abs().median().over("pair"),
            residual=c("diff")
            - c("centered")
            * (
                (c("diff") * c("centered")).sum().over("pair")
                / (c("centered").pow(2).sum().over("pair") + 0.00001)
            ),
        )
        .with_columns(
            adj=c("dev") / (0.0002 + c("mad")),
            zchange=c("diff") / (0.0002 + c("delta_std")),
            rchange=c("residual") / (0.0002 + c("residual").abs().median().over("pair")),
            max_delta=c("delta").max().over("pair") - c("delta"),
            second_diff=c("delta")
            - c("delta").sort(descending=True).get(1, null_on_oob=True).over("pair"),
        )
    )
    out = a.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("index"))
    for side, prefix in [("row", "next_"), ("second", "prev_")]:
        names = "delta dz dev rel_delta gap clock_gap overlap new_query p_other_side adj zchange pair_rank residual".split()
        if side == "row":
            names += "p_gap max_delta mad delta_std offset rchange second_diff".split()
        scores = b.select(c(side).alias("index"), *[c(x).alias(prefix + x) for x in names])
        out = out.join(scores, how="left", on="index", maintain_order="left", validate="1:1")
    return out.drop("index")


def extra(a):
    g = "search_id"
    p = c("price").log1p()
    age = c("item_age_days")
    h = c("hist_diff")
    match = (
        0.25 * c("word_recall")
        + 0.2 * c("stem_recall")
        + 0.003 * c("best_word_avg")
        + 0.1 * c("char_recall")
        + 0.0015 * c("token_sort")
    )
    a = a.with_columns(match=match)
    ref = ((c("match") - c("match").max().over(g)) * 7 + c("p_z").clip(-3, 3) * 0.45).exp()
    a = a.with_columns(ref=ref)
    ref_price = (p * c("ref")).sum().over(g) / (c("ref").sum().over(g) + 1e-8)
    prices_seen = (p * c("viewed").cast(pl.Float32)).sum().over(g) / c("viewed_sum").clip(
        lower_bound=1
    )
    near = (p - prices_seen).abs()
    hist = c("user_logcat_median_view_price_7d").log1p()
    sd = c("price_std").clip(lower_bound=0.15)
    signals = {
        "match": match,
        "match_rank": match.rank().over(g) / c("n"),
        "match_best": match - match.max().over(g),
        "match_diff": match - match.mean().over(g),
        "price_ref": p - ref_price,
        "price_dist": (p - ref_price).abs(),
        "price_refz": (p - ref_price) / sd,
        "price_seen": pl.when(c("viewed_sum") > 0).then(near),
        "price_seen_rank": pl.when(c("viewed_sum") > 0).then(near.rank().over(g)),
        "price_hist_z": h / sd,
        "price_hist_min": h - h.min().over(g),
        "price_hist_diff": h - h.mean().over(g),
        "price_hist_close": h - (hist - ref_price).abs(),
        "price_preferred": (p - (0.55 * hist + 0.45 * ref_price)).abs(),
        "price_share": pl.len().over(g, "price") / c("n"),
        "age_floor": pl.len().over(g, age.floor()),
        "age_similar": pl.len().over(g, (age * 144).floor()),
        "title_fresh": c("title_freq") / (age + 0.3),
        "price_left": (p - p.shift(1)).over(g, order_by="price"),
        "price_right": (p.shift(-1) - p).over(g, order_by="price"),
        "age_left": (age - age.shift(1)).over(g, order_by="item_age_days"),
        "age_right": (age.shift(-1) - age).over(g, order_by="item_age_days"),
        "other_locations": c("location_id").n_unique().over("item_id"),
        "other_queries": c("query").n_unique().over("item_id"),
        "other_title_locs": c("location_id").n_unique().over("title"),
        "same_city": pl.len().over("location_id", "item_id") - c("session_count").cast(pl.Int32),
        "other_p_diff": c("p_z") - c("p_z").mean().over("item_id"),
        "same_title_match": c("p_z") - c("p_z").mean().over(g, "title"),
        "same_price_match": c("p_z") - c("p_z").mean().over(g, "price"),
        "other_q_price": p - p.median().over("query"),
        "query_title_freq": pl.len().over("query", "title"),
        "repeat_title_cnt": pl.len().over("page", "title") - c("page_count").cast(pl.Int32),
        "abs_user_gap": c("price_user_gap").abs(),
        "above_others": c("pctr")
        - c("pctr").sort(descending=True).get(1, null_on_oob=True).over(g),
        "p_age": c("p_z") - 0.18 * c("age_rank"),
        "hist_match": (h < 0.015).sum().over(g),
        "query_exact": (c("word_recall") == 1).mean().over(g),
        "match_sd": match.std().over(g),
        "token_diff": (c("word_precision") - c("word_precision").mean().over(g)),
    }
    return a.select(**signals).hstack(pair_features(a))
