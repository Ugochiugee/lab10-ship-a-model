import pytest

from stationwatch import card, data, registry, serve, train
from stationwatch.config import Config

GOOD_INPUT = {
    "hour": 8,
    "weekday": 1,
    "temp_c": 18.0,
    "rain_mm": 0.0,
    "capacity": 23,
    "bikes_now": 3,
    "event_nearby": 0,
    "minutes_since_restock": 400,
}


@pytest.fixture(scope="module")
def fitted():
    cfg = Config(model_type="logreg", logreg_c=0.01)
    s = data.split_data(data.load_data(), cfg.seed)
    model = train.fit(train.build_model(cfg), s.X_train, s.y_train)
    base = train.fit(train.build_baseline(), s.X_train, s.y_train)
    meta = {
        "created_at": "2026-01-01T00:00:00+00:00",
        "git_commit": "test",
        "settings": cfg.to_dict(),
        "data": {
            "source": "test",
            "n_total": 6000,
            "positive_rate": 0.25,
            "n_train": 3600,
            "n_val": 1200,
            "n_test": 1200,
            "fingerprint": data.fingerprint(s.X_train, s.y_train),
        },
        "selection_metric": train.SELECTION_METRIC,
        "baseline_val": train.evaluate(base, s.X_val, s.y_val, 0.4),
        "val": train.evaluate(model, s.X_val, s.y_val, 0.4),
        "test": None,
    }
    return model, meta


def test_two_saves_two_versions_never_overwrite(tmp_path, fitted):
    model, meta = fitted
    v1 = registry.save_version(model, meta, tmp_path, card.render_card)
    first_bytes = (tmp_path / v1 / registry.MODEL_FILE).read_bytes()
    v2 = registry.save_version(model, meta, tmp_path, card.render_card)
    assert (v1, v2) == ("v0001", "v0002")
    assert (tmp_path / v1 / registry.MODEL_FILE).read_bytes() == first_bytes
    _, m1 = registry.load_version(tmp_path, "v0001")
    _, latest = registry.load_version(tmp_path, "latest")
    assert m1["version"] == "v0001"
    assert latest["version"] == "v0002"
    with pytest.raises(registry.VersionNotFoundError, match="v9999.*v0001, v0002"):
        registry.load_version(tmp_path, "v9999")


def test_damaged_model_file_is_refused(tmp_path, fitted):
    model, meta = fitted
    v = registry.save_version(model, meta, tmp_path)
    path = tmp_path / v / registry.MODEL_FILE
    # Appending bytes leaves a pickle that joblib would still load,
    # so only the hash check can catch it.
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(registry.IntegrityError, match="Refusing to load"):
        registry.load_version(tmp_path, v)


def test_model_card_has_headings_and_baseline(tmp_path, fitted):
    model, meta = fitted
    v = registry.save_version(model, meta, tmp_path, card.render_card)
    text = (tmp_path / v / registry.CARD_FILE).read_text()
    for heading in card.REQUIRED_HEADINGS:
        assert f"## {heading}\n" in text
    assert "Baseline (validation)" in text
    base_ap = meta["baseline_val"]["average_precision"]
    assert f"{base_ap:.3f}" in text


def test_app_gives_probability_for_good_input(fitted):
    model, _ = fitted
    p = serve.predict_proba(model, GOOD_INPUT)
    assert 0.0 <= p <= 1.0
    text = serve.make_predict_fn(model, 0.4)(*GOOD_INPUT.values())
    assert text.startswith("Chance of running empty in the next hour:")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"hour": 30}, "hour must be between 5 and 22"),
        ({"weekday": None}, "weekday is missing"),
        ({"bikes_now": 40}, "cannot be more than capacity"),
        ({"rain_mm": -1}, "rain_mm must be between"),
    ],
)
def test_app_gives_clear_message_for_bad_input(fitted, change, message):
    model, _ = fitted
    values = {**GOOD_INPUT, **change}
    text = serve.make_predict_fn(model, 0.4)(*values.values())
    assert text.startswith("Please fix the input:")
    assert message in text
