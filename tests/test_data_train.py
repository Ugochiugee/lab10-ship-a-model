import pytest

from stationwatch import data, train
from stationwatch.config import Config
from stationwatch.tracking import RunLog

FAST_FOREST = {"forest_n_estimators": 20, "forest_max_depth": 4}


@pytest.fixture(scope="module")
def df():
    return data.load_data()


def test_split_sizes_and_no_overlap(df):
    s = data.split_data(df, seed=42)
    assert (len(s.X_train), len(s.X_val), len(s.X_test)) == (3600, 1200, 1200)
    train_idx, val_idx, test_idx = (
        set(x.index) for x in (s.X_train, s.X_val, s.X_test)
    )
    assert not train_idx & val_idx
    assert not train_idx & test_idx
    assert not val_idx & test_idx
    assert len(train_idx | val_idx | test_idx) == len(df)
    # stratified: each part keeps about 1 in 4 positives
    for y in (s.y_train, s.y_val, s.y_test):
        assert abs(y.mean() - df["runs_empty"].mean()) < 0.01


def _run(df, cfg):
    s = data.split_data(df, cfg.seed)
    model = train.fit(train.build_model(cfg), s.X_train, s.y_train)
    metrics = train.evaluate(model, s.X_val, s.y_val, cfg.threshold)
    return metrics, data.fingerprint(s.X_train, s.y_train)


def test_same_seed_repeats_exactly_and_new_seed_changes_fingerprint(df):
    cfg = Config(model_type="forest", **FAST_FOREST)
    m1, fp1 = _run(df, cfg)
    m2, fp2 = _run(df, cfg)
    assert m1 == m2  # identical, not just close
    assert fp1 == fp2
    _, fp3 = _run(df, Config(model_type="forest", seed=7, **FAST_FOREST))
    assert fp3 != fp1


def test_chosen_model_beats_baseline(df):
    cfg = Config(model_type="logreg", logreg_c=0.01)
    s = data.split_data(df, cfg.seed)
    base = train.fit(train.build_baseline(), s.X_train, s.y_train)
    model = train.fit(train.build_model(cfg), s.X_train, s.y_train)
    b = train.evaluate(base, s.X_val, s.y_val, cfg.threshold)
    m = train.evaluate(model, s.X_val, s.y_val, cfg.threshold)
    metric = train.SELECTION_METRIC
    assert m[metric] > b[metric] + 0.3
    assert b["caught_empty"] == 0  # the baseline never warns


def test_run_log_records_and_finds_best(tmp_path):
    log = RunLog(tmp_path)
    log.log("baseline", {"model_type": "baseline"}, "fp", {"average_precision": 0.9})
    log.log("a", {"model_type": "logreg"}, "fp", {"average_precision": 0.5}, "abc")
    log.log("b", {"model_type": "forest"}, "fp", {"average_precision": 0.7}, "abc")
    runs = log.read()
    assert [r["run_id"] for r in runs] == ["baseline", "a", "b"]
    assert runs[1]["git_commit"] == "abc"
    assert runs[1]["data_fingerprint"] == "fp"
    assert log.best("average_precision")["run_id"] == "b"  # baseline excluded
