import pytest

from stationwatch.config import Config, ConfigError, load_config, parse_overrides


@pytest.fixture
def yaml_file(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("seed: 1\nthreshold: 0.3\nmodel_type: forest\n")
    return path


@pytest.mark.parametrize(
    ("env", "overrides", "expected_seed"),
    [
        ({}, {}, 1),  # file beats the default (42)
        ({"STATIONWATCH_SEED": "2"}, {}, 2),  # environment beats the file
        ({"STATIONWATCH_SEED": "2"}, {"seed": "3"}, 3),  # override beats all
    ],
)
def test_precedence(yaml_file, env, overrides, expected_seed):
    cfg = load_config(yaml_file, env=env, overrides=overrides)
    assert cfg.seed == expected_seed
    assert cfg.model_type == "forest"  # from the file, untouched by env/override


def test_defaults_without_file():
    assert load_config(None, env={}) == Config()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"threshold": "1.5"}, "threshold must be between 0 and 1"),
        ({"model_type": "svm"}, "model_type must be one of"),
        ({"seed": "abc"}, "must be int"),
        ({"thresold": "0.3"}, "Did you mean 'threshold'"),
    ],
)
def test_bad_settings_stop_with_clear_message(overrides, message):
    with pytest.raises(ConfigError, match=message):
        load_config(None, env={}, overrides=overrides)


def test_misspelled_env_var_and_file_key(tmp_path):
    with pytest.raises(ConfigError, match="STATIONWATCH_SED"):
        load_config(None, env={"STATIONWATCH_SED": "1"})
    bad = tmp_path / "bad.yaml"
    bad.write_text("logreg_cc: 1.0\n")
    with pytest.raises(ConfigError, match="logreg_c"):
        load_config(bad, env={})


def test_config_is_frozen_and_overrides_parse():
    cfg = Config()
    with pytest.raises(AttributeError):
        cfg.seed = 5  # type: ignore[misc]
    assert parse_overrides(["seed=7", "threshold=0.3"]) == {
        "seed": "7",
        "threshold": "0.3",
    }
