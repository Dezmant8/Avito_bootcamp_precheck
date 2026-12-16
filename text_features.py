"""Сходство запроса с заголовком и с остальными предложениями выдачи."""

import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from rapidfuzz import fuzz

WORDS = re.compile(r"[а-яa-z]+|[0-9]+")
TRANSLIT = str.maketrans(
    dict(
        zip(
            "абвгдежзийклмнопрстуфхцчшщъыьэюя",
            "a b v g d e zh z i i k l m n o p r s t u f h c ch sh sh _ y _ e yu ya".split(),
        )
    )
)
NAMES = """
qchars qwords qnum tchars twords tnum upper punct latin
has_phrase start_phrase match_position word_recall word_precision matched_words
stem_recall stem_precision number_recall extra_numbers
similarity partial_similarity token_similarity token_sort trans_similarity
best_word_avg best_word_min best_word_last match_chars
char_recall char_precision uncommon_match title_common title_max_sim title_dups
""".split()


def tokenize(s):
    return WORDS.findall(s.lower().replace("ё", "е"))


def trigrams(s):
    return {s[i : i + 3] for i in range(len(s) - 2)}


def stems(tokens):
    return {x if x.isdigit() or len(x) < 4 else x[:4] for x in tokens}


@lru_cache(maxsize=1024)
def query_parts(q):
    words = tokenize(q)
    tokens = set(words)
    s = " ".join(words)
    return (
        s,
        words,
        tokens,
        stems(tokens),
        {w for w in words if w.isdigit()},
        trigrams(s),
        s.translate(TRANSLIT),
    )


def group_features(q, titles, result):
    qs, qw, qt, qstem, qnum, qgrams, latin = query_parts(q)
    tokens = [tokenize(t) for t in titles]
    sets = [set(w) for w in tokens]
    stemsets = [stems(w) for w in sets]
    df = Counter(w for words in stemsets for w in words)
    normalized = [" ".join(w) for w in tokens]
    counts = Counter(normalized)
    qweight = sum(1 / (df[w] + 1) for w in qstem) or 1
    n = len(titles)
    for i, t in enumerate(titles):
        ts, tw, tt, tst = normalized[i], tokens[i], sets[i], stemsets[i]
        tnum = {w for w in tt if w.isdigit()}
        pos = ts.find(qs)
        exact = len(qt & tt)
        overlap = qstem & tst
        common = sum(df[w] - 1 for w in tst)
        grams = trigrams(ts)
        ng = len(qgrams & grams)
        best = [100 if w in tt else max((fuzz.ratio(w, v) for v in tt), default=0) for w in qw] or [
            0
        ]
        result[i] = (
            len(q),
            len(qw),
            len(qnum),
            len(t),
            len(tw),
            len(tnum),
            sum(c.isupper() for c in t),
            len(t) - sum(map(len, tw)) - len(tw) + 1,
            sum(c.isascii() and c.isalpha() for c in t),
            pos >= 0,
            pos == 0,
            pos,
            exact / max(len(qt), 1),
            exact / max(len(tt), 1),
            exact,
            len(overlap) / max(len(qstem), 1),
            len(overlap) / max(len(tst), 1),
            len(qnum & tnum) / len(qnum) if qnum else -1,
            len(tnum - qnum),
            fuzz.ratio(qs, ts),
            fuzz.partial_ratio(qs, ts),
            fuzz.token_set_ratio(qs, ts),
            fuzz.token_sort_ratio(qs, ts),
            fuzz.partial_ratio(latin, ts.translate(TRANSLIT)),
            sum(best) / len(best),
            min(best),
            best[-1],
            sum(len(x) for x in qt & tt),
            ng / max(len(qgrams), 1),
            ng / max(len(grams), 1),
            sum(1 / (df[w] + 1) for w in overlap) / qweight,
            common / (max(len(tst), 1) * max(n - 1, 1)),
            max((fuzz.ratio(ts, other) for j, other in enumerate(normalized) if j != i), default=0),
            counts[ts],
        )


def batch_features(batch):
    result = np.empty((sum(len(t) for q, t in batch), len(NAMES)), np.float32)
    offset = 0
    for q, titles in batch:
        group_features(q, titles, result[offset:])
        offset += len(titles)
    return result


def make_text(a, jobs):
    import polars as pl

    groups = a.group_by("search_id", maintain_order=True).agg(
        pl.col("query").fill_null("").first(), pl.col("title").fill_null("")
    )
    batches = [b.select("query", "title").rows() for b in groups.iter_slices(400)]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        values = np.vstack(list(pool.map(batch_features, batches)))
    return pl.DataFrame(values, schema=NAMES, orient="row")


if __name__ == "__main__":
    from pathlib import Path
    import polars as pl

    for name in ["train", "test"]:
        f = Path(".cache", name + ".parquet")
        a = pl.read_parquet(f, columns=["search_id", "query", "title"])
        assert a["search_id"].is_sorted()
        make_text(a, 9).write_parquet(f.with_suffix(".text.parquet"))
        print(name, "ready")
