"""Settings: defaults, environment parsing, validation, no import-time side effect."""

import dataclasses
import os
import subprocess
import sys

import pytest

import rag_engine.config as config_module
from rag_engine.config import DATE_FILTER_MODES, ConfigError, Settings

SECRET = "k3y-Zx9-DISTINCTIVE-41f7"

DEFAULTS = {
    "qdrant_host": "localhost",
    "qdrant_port": 6333,
    "qdrant_api_key": None,
    "qdrant_https": False,
    "model_name": "intfloat/multilingual-e5-base",
    "model_dim": 768,
    "passage_prefix": "passage: ",
    "query_prefix": "query: ",
    "backend": "torch",
    "batch_size": 100,
    "ocr_languages": "eng",
    "search_limit": 10,
    "search_max_limit": 50,
    "model_cache": None,
    "parity_min": 0.999,
    "onnx_threads": None,
    "qdrant_timeout": 60.0,
    "qdrant_write_retries": 1,
    "qdrant_keepalive_expiry": 4.0,
    "date_filter_mode": "auto",
    "date_filter_refresh": 300.0,
    "date_filter_retry": 30.0,
    "sparse_model": "Qdrant/bm25",
    "sparse_model_revision": "22b8d2af71a76161e18dd432d2cee0eefa66e412",
    "sparse_language": "english",
    "sparse_k": 1.2,
    "sparse_b": 0.75,
    "sparse_avg_len": 256.0,
    "sparse_token_max_length": 40,
}

# Every variable where a blank value means "use the default".
BLANK_FALLS_BACK = [
    "QDRANT_HOST",
    "QDRANT_PORT",
    "QDRANT_API_KEY",
    "QDRANT_HTTPS",
    "RAG_ENGINE_MODEL",
    "RAG_ENGINE_DIM",
    "RAG_ENGINE_BACKEND",
    "RAG_ENGINE_BATCH_SIZE",
    "RAG_ENGINE_OCR_LANGUAGES",
    "RAG_ENGINE_SEARCH_LIMIT",
    "RAG_ENGINE_SEARCH_MAX_LIMIT",
    "RAG_ENGINE_MODEL_CACHE",
    "RAG_ENGINE_PARITY_MIN",
    "RAG_ENGINE_ONNX_THREADS",
    "RAG_ENGINE_QDRANT_TIMEOUT",
    "RAG_ENGINE_QDRANT_WRITE_RETRIES",
    "RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY",
    "RAG_ENGINE_DATE_FILTER_MODE",
    "RAG_ENGINE_DATE_FILTER_REFRESH",
    "RAG_ENGINE_DATE_FILTER_RETRY",
    "RAG_ENGINE_SPARSE_MODEL",
    "RAG_ENGINE_SPARSE_MODEL_REVISION",
    "RAG_ENGINE_SPARSE_LANGUAGE",
    "RAG_ENGINE_SPARSE_K",
    "RAG_ENGINE_SPARSE_B",
    "RAG_ENGINE_SPARSE_AVG_LEN",
    "RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH",
]


def test_defaults_with_empty_environment():
    assert dataclasses.asdict(Settings.from_env({})) == DEFAULTS


def test_direct_construction_uses_the_same_defaults():
    assert Settings() == Settings.from_env({})


def test_every_field_is_covered_by_the_defaults_table():
    assert {f.name for f in dataclasses.fields(Settings)} == set(DEFAULTS)


def test_settings_are_frozen():
    settings = Settings.from_env({})
    with pytest.raises(dataclasses.FrozenInstanceError):
        settings.qdrant_port = 1


def test_all_values_read_from_the_mapping():
    env = {
        "QDRANT_HOST": " qdrant.internal ",
        "QDRANT_PORT": " 6334 ",
        "QDRANT_API_KEY": "  s3cret  ",
        "QDRANT_HTTPS": "true",
        "RAG_ENGINE_MODEL": "intfloat/multilingual-e5-small",
        "RAG_ENGINE_DIM": "384",
        "RAG_ENGINE_PASSAGE_PREFIX": "doc: ",
        "RAG_ENGINE_QUERY_PREFIX": "q: ",
        "RAG_ENGINE_BACKEND": "ONNX",
        "RAG_ENGINE_BATCH_SIZE": "32",
        "RAG_ENGINE_OCR_LANGUAGES": "eng+fra",
        "RAG_ENGINE_SEARCH_LIMIT": "5",
        "RAG_ENGINE_SEARCH_MAX_LIMIT": "20",
        "RAG_ENGINE_MODEL_CACHE": "/var/cache/models",
        "RAG_ENGINE_PARITY_MIN": " 0.9995 ",
        "RAG_ENGINE_ONNX_THREADS": " 2 ",
        "RAG_ENGINE_QDRANT_TIMEOUT": " 15 ",
        "RAG_ENGINE_QDRANT_WRITE_RETRIES": " 2 ",
        "RAG_ENGINE_QDRANT_KEEPALIVE_EXPIRY": " 3.5 ",
        "RAG_ENGINE_DATE_FILTER_MODE": " Interval ",
        "RAG_ENGINE_DATE_FILTER_REFRESH": " 30 ",
        "RAG_ENGINE_DATE_FILTER_RETRY": "5",
        "RAG_ENGINE_SPARSE_MODEL": " other/bm25 ",
        "RAG_ENGINE_SPARSE_MODEL_REVISION": " " + "ab" * 20 + " ",
        "RAG_ENGINE_SPARSE_LANGUAGE": " French ",
        "RAG_ENGINE_SPARSE_K": "1.5",
        "RAG_ENGINE_SPARSE_B": " 0.5 ",
        "RAG_ENGINE_SPARSE_AVG_LEN": "180",
        "RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH": "30",
    }
    assert dataclasses.asdict(Settings.from_env(env)) == {
        "qdrant_host": "qdrant.internal",
        "qdrant_port": 6334,
        "qdrant_api_key": "s3cret",
        "qdrant_https": True,
        "model_name": "intfloat/multilingual-e5-small",
        "model_dim": 384,
        "passage_prefix": "doc: ",
        "query_prefix": "q: ",
        "backend": "onnx",
        "batch_size": 32,
        "ocr_languages": "eng+fra",
        "search_limit": 5,
        "search_max_limit": 20,
        "model_cache": "/var/cache/models",
        "parity_min": 0.9995,
        "onnx_threads": 2,
        "qdrant_timeout": 15.0,
        "qdrant_write_retries": 2,
        "qdrant_keepalive_expiry": 3.5,
        "date_filter_mode": "interval",
        "date_filter_refresh": 30.0,
        "date_filter_retry": 5.0,
        "sparse_model": "other/bm25",
        "sparse_model_revision": "ab" * 20,
        "sparse_language": "french",
        "sparse_k": 1.5,
        "sparse_b": 0.5,
        "sparse_avg_len": 180.0,
        "sparse_token_max_length": 30,
    }


def test_from_env_defaults_to_os_environ(monkeypatch):
    monkeypatch.setenv("QDRANT_PORT", "7000")
    assert Settings.from_env().qdrant_port == 7000


@pytest.mark.parametrize("name", BLANK_FALLS_BACK)
@pytest.mark.parametrize("blank", ["", "   ", "\t"])
def test_blank_value_falls_back_to_default(name, blank):
    assert dataclasses.asdict(Settings.from_env({name: blank})) == DEFAULTS


# --- booleans ---------------------------------------------------------------


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "Yes", "on", " On "])
def test_https_true_values(raw):
    assert Settings.from_env({"QDRANT_HTTPS": raw}).qdrant_https is True


@pytest.mark.parametrize("raw", ["", "0", "false", "False", "NO", "off", " off "])
def test_https_false_values(raw):
    assert Settings.from_env({"QDRANT_HTTPS": raw}).qdrant_https is False


def test_https_invalid_value_names_variable_and_value():
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"QDRANT_HTTPS": "maybe"})
    assert "QDRANT_HTTPS" in str(excinfo.value)
    assert "'maybe'" in str(excinfo.value)


# --- integers ---------------------------------------------------------------


def test_config_error_is_a_value_error():
    assert issubclass(ConfigError, ValueError)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("QDRANT_PORT", "abc"),
        ("QDRANT_PORT", "6333.0"),
        ("QDRANT_PORT", "0"),
        ("QDRANT_PORT", "-1"),
        ("QDRANT_PORT", "65536"),
        ("RAG_ENGINE_DIM", "wide"),
        ("RAG_ENGINE_DIM", "0"),
        ("RAG_ENGINE_BATCH_SIZE", "0"),
        ("RAG_ENGINE_BATCH_SIZE", "-5"),
        ("RAG_ENGINE_BATCH_SIZE", "many"),
        ("RAG_ENGINE_SEARCH_LIMIT", "0"),
        ("RAG_ENGINE_SEARCH_LIMIT", "ten"),
        ("RAG_ENGINE_SEARCH_MAX_LIMIT", "0"),
        ("RAG_ENGINE_SEARCH_MAX_LIMIT", "1e2"),
        ("RAG_ENGINE_BACKEND", "tensorflow"),
        ("RAG_ENGINE_OCR_LANGUAGES", "eng,fra"),
        ("RAG_ENGINE_OCR_LANGUAGES", "eng fra"),
        ("RAG_ENGINE_OCR_LANGUAGES", "eng++fra"),
        ("RAG_ENGINE_OCR_LANGUAGES", "+eng"),
    ],
)
def test_invalid_value_names_variable_and_value(name, raw):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({name: raw})
    message = str(excinfo.value)
    assert name in message
    assert raw in message


@pytest.mark.parametrize("raw", ["1", "65535"])
def test_port_bounds_accepted(raw):
    assert Settings.from_env({"QDRANT_PORT": raw}).qdrant_port == int(raw)


# --- search limits ----------------------------------------------------------


def test_search_limit_may_equal_the_maximum():
    settings = Settings.from_env({"RAG_ENGINE_SEARCH_LIMIT": "50"})
    assert (settings.search_limit, settings.search_max_limit) == (50, 50)


def test_search_limit_above_maximum_is_refused():
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"RAG_ENGINE_SEARCH_LIMIT": "51"})
    message = str(excinfo.value)
    assert "RAG_ENGINE_SEARCH_LIMIT" in message and "RAG_ENGINE_SEARCH_MAX_LIMIT" in message
    assert "51" in message and "50" in message


def test_maximum_below_default_limit_is_refused():
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"RAG_ENGINE_SEARCH_MAX_LIMIT": "5"})
    message = str(excinfo.value)
    assert "RAG_ENGINE_SEARCH_LIMIT=10" in message
    assert "RAG_ENGINE_SEARCH_MAX_LIMIT=5" in message


# --- backend ----------------------------------------------------------------


@pytest.mark.parametrize("raw", ["onnx", "ONNX", " Onnx "])
def test_backend_is_case_insensitive_in_the_environment(raw):
    assert Settings.from_env({"RAG_ENGINE_BACKEND": raw}).backend == "onnx"


def test_invalid_backend_echoes_the_raw_value():
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"RAG_ENGINE_BACKEND": "  TensorFlow "})
    message = str(excinfo.value)
    assert "RAG_ENGINE_BACKEND='  TensorFlow '" in message
    assert "torch" in message and "onnx" in message


# --- prefixes ---------------------------------------------------------------


PREFIXES = [
    ("RAG_ENGINE_PASSAGE_PREFIX", "passage_prefix", "passage: "),
    ("RAG_ENGINE_QUERY_PREFIX", "query_prefix", "query: "),
]


def test_prefixes_are_not_stripped():
    settings = Settings.from_env(
        {"RAG_ENGINE_PASSAGE_PREFIX": "  passage:  ", "RAG_ENGINE_QUERY_PREFIX": "query:\t"}
    )
    assert settings.passage_prefix == "  passage:  "
    assert settings.query_prefix == "query:\t"


@pytest.mark.parametrize(("name", "field", "default"), PREFIXES)
def test_empty_prefix_variable_gives_the_default(name, field, default):
    # A compose passthrough of an unset variable arrives as the empty string.
    assert getattr(Settings.from_env({name: ""}), field) == default


@pytest.mark.parametrize(("name", "field", "default"), PREFIXES)
@pytest.mark.parametrize("raw", ["none", "None", "NONE", "  none\t", " nOnE "])
def test_none_means_no_prefix(name, field, default, raw):
    assert getattr(Settings.from_env({name: raw}), field) == ""


@pytest.mark.parametrize(("name", "field", "default"), PREFIXES)
@pytest.mark.parametrize("raw", [" ", "   ", "none: ", "no", "passage:", " x "])
def test_any_other_prefix_is_taken_verbatim(name, field, default, raw):
    assert getattr(Settings.from_env({name: raw}), field) == raw


def test_one_prefix_set_leaves_the_other_at_its_default():
    settings = Settings.from_env({"RAG_ENGINE_QUERY_PREFIX": "none"})
    assert settings.passage_prefix == "passage: "
    assert settings.query_prefix == ""


def test_direct_construction_takes_prefixes_verbatim():
    settings = Settings(passage_prefix="", query_prefix="none")
    assert settings.passage_prefix == ""
    assert settings.query_prefix == "none"


# --- OCR languages ----------------------------------------------------------


@pytest.mark.parametrize("raw", ["eng", "eng+fra", "chi_sim+eng", "script/Latin", " deu+eng "])
def test_ocr_languages_accepted(raw):
    assert Settings.from_env({"RAG_ENGINE_OCR_LANGUAGES": raw}).ocr_languages == raw.strip()


def test_ocr_settings_of_the_previous_engine_are_not_read():
    # ENABLE_OCR / TESSDATA_PREFIX never held a language list: they do not change the settings.
    env = {"ENABLE_OCR": "true", "TESSDATA_PREFIX": "/nonexistent/tessdata"}
    assert Settings.from_env(env).ocr_languages == "eng"


# --- direct construction is validated too -----------------------------------


def test_direct_construction_is_validated():
    with pytest.raises(ConfigError, match="RAG_ENGINE_SEARCH_LIMIT=100.*RAG_ENGINE_SEARCH_MAX_LIMIT=50"):
        Settings(search_limit=100, search_max_limit=50)
    with pytest.raises(ConfigError, match="RAG_ENGINE_BACKEND='tensorflow'"):
        Settings(backend="tensorflow")
    with pytest.raises(ConfigError, match="RAG_ENGINE_BATCH_SIZE=0"):
        Settings(batch_size=0)


INT_FIELDS = [
    ("qdrant_port", "QDRANT_PORT"),
    ("model_dim", "RAG_ENGINE_DIM"),
    ("batch_size", "RAG_ENGINE_BATCH_SIZE"),
    ("search_limit", "RAG_ENGINE_SEARCH_LIMIT"),
    ("search_max_limit", "RAG_ENGINE_SEARCH_MAX_LIMIT"),
]

STR_FIELDS = [
    ("qdrant_host", "QDRANT_HOST"),
    ("model_name", "RAG_ENGINE_MODEL"),
    ("passage_prefix", "RAG_ENGINE_PASSAGE_PREFIX"),
    ("query_prefix", "RAG_ENGINE_QUERY_PREFIX"),
    ("backend", "RAG_ENGINE_BACKEND"),
    ("ocr_languages", "RAG_ENGINE_OCR_LANGUAGES"),
]


@pytest.mark.parametrize(("field", "variable"), INT_FIELDS)
@pytest.mark.parametrize("value", [True, False, 5.0, 5.5, "5", None, [5]])
def test_direct_integers_must_be_real_integers(field, variable, value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(**{field: value})
    message = str(excinfo.value)
    assert variable in message
    assert repr(value) in message
    assert type(value).__name__ in message


@pytest.mark.parametrize("value", ["false", "true", "", 0, 1, None])
def test_direct_https_must_be_a_real_boolean(value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(qdrant_https=value)
    message = str(excinfo.value)
    assert "QDRANT_HTTPS" in message
    assert repr(value) in message


@pytest.mark.parametrize(("field", "variable"), STR_FIELDS)
@pytest.mark.parametrize("value", [None, 5, b"torch", ["eng"]])
def test_direct_strings_must_be_strings(field, variable, value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(**{field: value})
    message = str(excinfo.value)
    assert variable in message
    assert repr(value) in message


@pytest.mark.parametrize(
    ("field", "variable"), [("qdrant_host", "QDRANT_HOST"), ("model_name", "RAG_ENGINE_MODEL")]
)
@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_direct_empty_host_or_model_is_refused(field, variable, value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(**{field: value})
    assert variable in str(excinfo.value)


@pytest.mark.parametrize("field", ["qdrant_api_key", "model_cache"])
@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_direct_blank_optional_string_becomes_none(field, value):
    assert getattr(Settings(**{field: value}), field) is None


def test_direct_optional_strings_must_be_strings_or_none():
    with pytest.raises(ConfigError, match="RAG_ENGINE_MODEL_CACHE=5"):
        Settings(model_cache=5)
    with pytest.raises(ConfigError, match="QDRANT_API_KEY"):
        Settings(qdrant_api_key=12345)


@pytest.mark.parametrize("value", ["ONNX", "Torch", " onnx", "onnx "])
def test_direct_backend_is_matched_exactly(value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(backend=value)
    assert f"RAG_ENGINE_BACKEND={value!r}" in str(excinfo.value)


def test_direct_construction_accepts_valid_values():
    settings = Settings(
        qdrant_host="qdrant.internal",
        qdrant_port=6334,
        qdrant_api_key=SECRET,
        qdrant_https=True,
        backend="onnx",
        model_cache="/var/cache/models",
    )
    assert settings.qdrant_api_key == SECRET
    assert settings.qdrant_https is True
    assert settings.backend == "onnx"


# --- the API key is never printed -------------------------------------------


def test_api_key_is_absent_from_repr_and_str():
    for settings in (Settings(qdrant_api_key=SECRET), Settings.from_env({"QDRANT_API_KEY": SECRET})):
        assert settings.qdrant_api_key == SECRET
        for text in (repr(settings), str(settings), f"{settings}", f"{settings!r}", f"{[settings]}"):
            assert SECRET not in text
            assert "qdrant_api_key=<set>" in text


def test_repr_says_when_no_api_key_is_set():
    text = repr(Settings())
    assert "qdrant_api_key=<unset>" in text
    assert "qdrant_host='localhost'" in text
    assert "qdrant_port=6333" in text


def test_repr_shows_every_field():
    text = repr(Settings())
    assert text.startswith("Settings(") and text.endswith(")")
    for field in dataclasses.fields(Settings):
        assert f"{field.name}=" in text


INVALID_ENV = [
    {"QDRANT_PORT": "abc"},
    {"QDRANT_PORT": "0"},
    {"QDRANT_HTTPS": "maybe"},
    {"RAG_ENGINE_DIM": "0"},
    {"RAG_ENGINE_BACKEND": "tensorflow"},
    {"RAG_ENGINE_BATCH_SIZE": "many"},
    {"RAG_ENGINE_OCR_LANGUAGES": "eng,fra"},
    {"RAG_ENGINE_SEARCH_LIMIT": "51"},
    {"RAG_ENGINE_SEARCH_MAX_LIMIT": "5"},
    {"RAG_ENGINE_PARITY_MIN": "high"},
    {"RAG_ENGINE_PARITY_MIN": "0"},
    {"RAG_ENGINE_PARITY_MIN": "1.5"},
    {"RAG_ENGINE_ONNX_THREADS": "0"},
    {"RAG_ENGINE_ONNX_THREADS": "all"},
]

INVALID_KWARGS = [
    {"qdrant_host": ""},
    {"qdrant_host": 5},
    {"qdrant_port": "6333"},
    {"qdrant_port": 0},
    {"qdrant_https": "false"},
    {"model_name": ""},
    {"model_dim": 1.5},
    {"passage_prefix": None},
    {"query_prefix": 3},
    {"backend": "ONNX"},
    {"batch_size": True},
    {"ocr_languages": "eng,fra"},
    {"search_limit": 100},
    {"search_max_limit": 5},
    {"model_cache": 5},
    {"parity_min": 1},
    {"parity_min": 0.0},
    {"onnx_threads": 0},
    {"onnx_threads": "2"},
    {"qdrant_timeout": 0},
    {"qdrant_timeout": "60"},
    {"date_filter_mode": "Interval"},
    {"date_filter_mode": None},
    {"date_filter_refresh": -1},
    {"date_filter_refresh": "300"},
    {"date_filter_retry": -1},
    {"date_filter_retry": True},
]


@pytest.mark.parametrize("env", INVALID_ENV)
def test_api_key_is_absent_from_environment_errors(env):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"QDRANT_API_KEY": SECRET, **env})
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(excinfo.value)


@pytest.mark.parametrize("kwargs", INVALID_KWARGS)
def test_api_key_is_absent_from_direct_construction_errors(kwargs):
    with pytest.raises(ConfigError) as excinfo:
        Settings(qdrant_api_key=SECRET, **kwargs)
    assert SECRET not in str(excinfo.value)
    assert SECRET not in repr(excinfo.value)


@pytest.mark.parametrize("value", [SECRET.encode(), [SECRET], {"key": SECRET}])
def test_api_key_of_the_wrong_type_is_refused_without_echoing_it(value):
    with pytest.raises(ConfigError) as excinfo:
        Settings(qdrant_api_key=value)
    message = str(excinfo.value)
    assert "QDRANT_API_KEY" in message
    assert type(value).__name__ in message
    assert SECRET not in message


# --- echoed values are truncated --------------------------------------------

HUGE = "x" * 5000


@pytest.mark.parametrize(
    "env",
    [
        {"QDRANT_PORT": HUGE},
        {"QDRANT_HTTPS": HUGE},
        {"RAG_ENGINE_BACKEND": HUGE},
        {"RAG_ENGINE_OCR_LANGUAGES": HUGE + "+"},
        {"RAG_ENGINE_SEARCH_LIMIT": "9" * 4000},
        {"RAG_ENGINE_SEARCH_MAX_LIMIT": "-" + "9" * 4000},
    ],
)
def test_huge_environment_value_is_truncated_in_the_error(env):
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env(env)
    message = str(excinfo.value)
    assert next(iter(env)) in message
    assert len(message) < 300
    assert "…" in message
    assert "x" * 81 not in message and "9" * 81 not in message


@pytest.mark.parametrize(
    "kwargs",
    [
        {"qdrant_host": [HUGE]},
        {"qdrant_port": HUGE},
        {"qdrant_https": HUGE},
        {"backend": HUGE},
        {"ocr_languages": HUGE + "+"},
        {"model_cache": [HUGE]},
        {"search_limit": 10**400},
    ],
)
def test_huge_direct_value_is_truncated_in_the_error(kwargs):
    with pytest.raises(ConfigError) as excinfo:
        Settings(**kwargs)
    message = str(excinfo.value)
    assert len(message) < 300
    assert "…" in message


def test_integer_too_large_to_print_still_raises_a_config_error():
    with pytest.raises(ConfigError) as excinfo:
        Settings(qdrant_port=10**5000)
    message = str(excinfo.value)
    assert "QDRANT_PORT" in message
    assert len(message) < 300


def test_short_values_are_echoed_in_full():
    value = "y" * 70
    with pytest.raises(ConfigError) as excinfo:
        Settings.from_env({"RAG_ENGINE_BACKEND": value})
    assert repr(value) in str(excinfo.value)
    assert "…" not in str(excinfo.value)


# --- no side effect at import -----------------------------------------------


def _run(code, env, cwd=None):
    # The engine is found from any working directory, also when it is not installed and the
    # tests were started with a relative PYTHONPATH (PYTHONPATH=src).
    source = os.path.dirname(os.path.dirname(os.path.abspath(config_module.__file__)))
    env = dict(env, PYTHONPATH=os.pathsep.join(filter(None, [source, env.get("PYTHONPATH")])))
    return subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, check=False
    )


def _clean_environment():
    """The current environment without any variable the settings read."""
    return {
        name: value for name, value in os.environ.items() if not name.startswith(("QDRANT_", "RAG_ENGINE_"))
    }


def test_import_does_not_read_the_environment():
    env = dict(os.environ, QDRANT_PORT="abc", QDRANT_HTTPS="maybe", RAG_ENGINE_BACKEND="nope")
    code = (
        "import sys\n"
        "import rag_engine.config as config\n"
        "assert 'dotenv' not in sys.modules\n"
        "try:\n"
        "    config.Settings.from_env()\n"
        "except config.ConfigError as exc:\n"
        "    assert 'QDRANT_PORT' in str(exc), exc\n"
        "    print('from_env raised')\n"
    )
    result = _run(code, env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "from_env raised"


def test_variable_changed_after_import_is_seen():
    # Nothing is snapshotted at import: the environment is read on every call.
    env = dict(_clean_environment(), QDRANT_PORT="7001", RAG_ENGINE_PASSAGE_PREFIX="before: ")
    code = (
        "import os\n"
        "import rag_engine.config as config\n"
        "os.environ['QDRANT_PORT'] = '7123'\n"
        "os.environ['QDRANT_HOST'] = 'late.internal'\n"
        "os.environ['RAG_ENGINE_PASSAGE_PREFIX'] = 'after: '\n"
        "first = config.Settings.from_env()\n"
        "print(first.qdrant_port, first.qdrant_host, repr(first.passage_prefix))\n"
        "del os.environ['QDRANT_PORT']\n"
        "print(config.Settings.from_env().qdrant_port)\n"
    )
    result = _run(code, env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["7123 late.internal 'after: '", "6333"]


def test_dotenv_file_in_the_working_directory_is_ignored(tmp_path):
    (tmp_path / ".env").write_text(
        "QDRANT_PORT=7999\nQDRANT_HOST=from-dotenv.internal\nRAG_ENGINE_BACKEND=onnx\n",
        encoding="utf-8",
    )
    code = (
        "import os, sys\n"
        "import rag_engine.config as config\n"
        "assert os.path.exists('.env'), os.getcwd()\n"
        "settings = config.Settings.from_env()\n"
        "assert 'dotenv' not in sys.modules\n"
        "assert 'QDRANT_PORT' not in os.environ\n"
        "print(settings.qdrant_port, settings.qdrant_host, settings.backend)\n"
    )
    result = _run(code, _clean_environment(), cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "6333 localhost torch"


# ---------------------------------------------------------------------------
# parity_min
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("raw", "expected"), [("1", 1.0), ("1.0", 1.0), ("0.5", 0.5), ("9.99e-1", 0.999)])
def test_parity_min_is_read_as_a_number(raw, expected):
    value = Settings.from_env({"RAG_ENGINE_PARITY_MIN": raw}).parity_min
    assert type(value) is float
    assert value == expected


@pytest.mark.parametrize("raw", ["high", "0,999", "0.999x"])
def test_parity_min_that_is_not_a_number_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_PARITY_MIN=.*not a number"):
        Settings.from_env({"RAG_ENGINE_PARITY_MIN": raw})


@pytest.mark.parametrize("raw", ["0", "-0.5", "1.0001", "2", "nan", "inf", "-inf"])
def test_parity_min_outside_its_range_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_PARITY_MIN=.*above 0 and at most 1"):
        Settings.from_env({"RAG_ENGINE_PARITY_MIN": raw})


@pytest.mark.parametrize("value", [0.0, -0.1, 1.0000001, float("nan"), float("inf")])
def test_direct_parity_min_outside_its_range_is_refused(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_PARITY_MIN"):
        Settings(parity_min=value)


@pytest.mark.parametrize("value", [1, True, "0.999", None])
def test_direct_parity_min_must_be_a_float(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_PARITY_MIN=.*must be a float"):
        Settings(parity_min=value)


def test_direct_parity_min_accepts_the_bounds_of_its_range():
    assert Settings(parity_min=1.0).parity_min == 1.0
    assert Settings(parity_min=1e-9).parity_min == 1e-9


# ---------------------------------------------------------------------------
# onnx_threads
# ---------------------------------------------------------------------------
def test_onnx_threads_default_leaves_the_choice_to_the_runtime():
    assert Settings().onnx_threads is None
    assert Settings.from_env({}).onnx_threads is None
    assert Settings.from_env({"RAG_ENGINE_ONNX_THREADS": "  "}).onnx_threads is None


@pytest.mark.parametrize(("raw", "expected"), [("1", 1), (" 4 ", 4), ("64", 64)])
def test_onnx_threads_is_read_as_an_integer(raw, expected):
    value = Settings.from_env({"RAG_ENGINE_ONNX_THREADS": raw}).onnx_threads
    assert type(value) is int
    assert value == expected


@pytest.mark.parametrize("raw", ["two", "2.0", "1,5", "auto"])
def test_onnx_threads_that_is_not_an_integer_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_ONNX_THREADS=.*not an integer"):
        Settings.from_env({"RAG_ENGINE_ONNX_THREADS": raw})


@pytest.mark.parametrize("raw", ["0", "-1"])
def test_onnx_threads_below_one_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_ONNX_THREADS=.*at least 1"):
        Settings.from_env({"RAG_ENGINE_ONNX_THREADS": raw})


@pytest.mark.parametrize("value", [0, -2])
def test_direct_onnx_threads_below_one_is_refused(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_ONNX_THREADS=.*at least 1"):
        Settings(onnx_threads=value)


@pytest.mark.parametrize("value", [True, 2.0, "2"])
def test_direct_onnx_threads_must_be_an_integer_or_none(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_ONNX_THREADS=.*must be an integer or None"):
        Settings(onnx_threads=value)


def test_direct_onnx_threads_accepts_a_positive_integer_and_none():
    assert Settings(onnx_threads=1).onnx_threads == 1
    assert Settings(onnx_threads=None).onnx_threads is None


# ---------------------------------------------------------------------------
# qdrant_timeout
# ---------------------------------------------------------------------------
def test_qdrant_timeout_defaults_to_sixty_seconds():
    assert Settings().qdrant_timeout == 60
    assert Settings.from_env({}).qdrant_timeout == 60
    assert Settings.from_env({"RAG_ENGINE_QDRANT_TIMEOUT": "  "}).qdrant_timeout == 60


@pytest.mark.parametrize(
    ("raw", "expected"), [("5", 5.0), (" 120 ", 120.0), ("2.5", 2.5), ("1e2", 100.0), ("0.25", 0.25)]
)
def test_qdrant_timeout_is_read_as_a_number_of_seconds(raw, expected):
    value = Settings.from_env({"RAG_ENGINE_QDRANT_TIMEOUT": raw}).qdrant_timeout
    assert type(value) is float
    assert value == expected


@pytest.mark.parametrize("raw", ["soon", "1,5", "60s", "1 minute"])
def test_qdrant_timeout_that_is_not_a_number_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_TIMEOUT=.*not a number"):
        Settings.from_env({"RAG_ENGINE_QDRANT_TIMEOUT": raw})


@pytest.mark.parametrize("raw", ["0", "0.0", "-1", "-0.5", "nan", "inf", "-inf"])
def test_qdrant_timeout_that_is_not_positive_and_finite_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_TIMEOUT=.*positive number of seconds"):
        Settings.from_env({"RAG_ENGINE_QDRANT_TIMEOUT": raw})


@pytest.mark.parametrize("value", [1, 30, 2.5, 0.001])
def test_direct_qdrant_timeout_accepts_a_positive_integer_or_float(value):
    assert Settings(qdrant_timeout=value).qdrant_timeout == value


@pytest.mark.parametrize("value", [0, 0.0, -1, -2.5, float("nan"), float("inf"), 10**400])
def test_direct_qdrant_timeout_that_is_not_positive_and_finite_is_refused(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_TIMEOUT=.*positive number of seconds"):
        Settings(qdrant_timeout=value)


@pytest.mark.parametrize("value", [True, "60", None, [60]])
def test_direct_qdrant_timeout_must_be_a_number(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_QDRANT_TIMEOUT=.*must be a number"):
        Settings(qdrant_timeout=value)


# ---------------------------------------------------------------------------
# date_filter_mode and date_filter_refresh
# ---------------------------------------------------------------------------
def test_the_date_filter_modes_are_the_three_documented_ones():
    assert DATE_FILTER_MODES == ("auto", "interval", "legacy")
    assert Settings.date_filter_mode == "auto"
    assert Settings.date_filter_refresh == 300.0


@pytest.mark.parametrize("mode", DATE_FILTER_MODES)
def test_date_filter_mode_is_read_stripped_and_lower_cased_from_the_environment(mode):
    assert Settings.from_env({"RAG_ENGINE_DATE_FILTER_MODE": f" {mode.upper()} "}).date_filter_mode == mode
    assert Settings(date_filter_mode=mode).date_filter_mode == mode


@pytest.mark.parametrize("raw", ["intervals", "on", "v2", "auto,legacy"])
def test_an_unknown_date_filter_mode_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_MODE=.*auto, interval, legacy"):
        Settings.from_env({"RAG_ENGINE_DATE_FILTER_MODE": raw})
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_MODE=.*auto, interval, legacy"):
        Settings(date_filter_mode=raw)


@pytest.mark.parametrize("value", ["AUTO", " auto", 1, True, None])
def test_direct_date_filter_mode_is_matched_exactly(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_MODE="):
        Settings(date_filter_mode=value)


@pytest.mark.parametrize(("raw", "expected"), [("0", 0.0), (" 60 ", 60.0), ("2.5", 2.5), ("1e3", 1000.0)])
def test_date_filter_refresh_is_read_as_a_number_of_seconds(raw, expected):
    value = Settings.from_env({"RAG_ENGINE_DATE_FILTER_REFRESH": raw}).date_filter_refresh
    assert type(value) is float
    assert value == expected


@pytest.mark.parametrize("raw", ["soon", "5m", "1,5"])
def test_date_filter_refresh_that_is_not_a_number_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_REFRESH=.*not a number"):
        Settings.from_env({"RAG_ENGINE_DATE_FILTER_REFRESH": raw})


@pytest.mark.parametrize("raw", ["-1", "-0.5", "nan", "inf", "-inf"])
def test_date_filter_refresh_that_is_negative_or_not_finite_is_refused(raw):
    with pytest.raises(
        ConfigError, match="RAG_ENGINE_DATE_FILTER_REFRESH=.*zero or a positive number of seconds"
    ):
        Settings.from_env({"RAG_ENGINE_DATE_FILTER_REFRESH": raw})


@pytest.mark.parametrize("value", [0, 0.0, 1, 30, 2.5])
def test_direct_date_filter_refresh_accepts_zero_and_positive_numbers(value):
    assert Settings(date_filter_refresh=value).date_filter_refresh == value


@pytest.mark.parametrize("value", [-1, -0.5, float("nan"), float("inf"), 10**400])
def test_direct_date_filter_refresh_that_is_negative_or_not_finite_is_refused(value):
    with pytest.raises(
        ConfigError, match="RAG_ENGINE_DATE_FILTER_REFRESH=.*zero or a positive number of seconds"
    ):
        Settings(date_filter_refresh=value)


@pytest.mark.parametrize("value", [True, "300", None, [300]])
def test_direct_date_filter_refresh_must_be_a_number(value):
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_REFRESH=.*must be a number"):
        Settings(date_filter_refresh=value)


def test_date_filter_retry_defaults_to_thirty_seconds_and_follows_the_rules_of_the_refresh():
    assert Settings.date_filter_retry == 30.0 and Settings().date_filter_retry == 30.0
    assert Settings.from_env({"RAG_ENGINE_DATE_FILTER_RETRY": " 0 "}).date_filter_retry == 0.0
    assert Settings(date_filter_retry=2).date_filter_retry == 2
    with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_RETRY=.*not a number"):
        Settings.from_env({"RAG_ENGINE_DATE_FILTER_RETRY": "soon"})
    for raw in ("-1", "nan", "inf"):
        with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_RETRY=.*zero or a positive number"):
            Settings.from_env({"RAG_ENGINE_DATE_FILTER_RETRY": raw})
    for value in ("30", None, [30]):
        with pytest.raises(ConfigError, match="RAG_ENGINE_DATE_FILTER_RETRY=.*must be a number"):
            Settings(date_filter_retry=value)


def test_the_default_sparse_revision_is_the_one_the_sparse_table_pins():
    from rag_engine.sparse import SPARSE_MODELS

    settings = Settings()
    assert SPARSE_MODELS[settings.sparse_model].revision == settings.sparse_model_revision


@pytest.mark.parametrize("raw", ["main", "AB" * 20, "ab" * 19, "ab" * 21, "g" * 40])
def test_a_sparse_revision_that_is_not_a_commit_is_refused(raw):
    with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_MODEL_REVISION=.*40 lower-case hexadecimal"):
        Settings.from_env({"RAG_ENGINE_SPARSE_MODEL_REVISION": raw})
    with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_MODEL_REVISION="):
        Settings(sparse_model_revision=raw)


def test_the_sparse_model_must_be_a_non_empty_string():
    with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_MODEL=.*must not be empty"):
        Settings(sparse_model="  ")
    for value in (None, 3):
        with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_MODEL=.*must be a string"):
            Settings(sparse_model=value)
        with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_MODEL_REVISION=.*must be a string"):
            Settings(sparse_model_revision=value)


@pytest.mark.parametrize(
    "name, raw",
    [
        ("RAG_ENGINE_SPARSE_K", "0"),
        ("RAG_ENGINE_SPARSE_K", "-1"),
        ("RAG_ENGINE_SPARSE_K", "nan"),
        ("RAG_ENGINE_SPARSE_B", "1.1"),
        ("RAG_ENGINE_SPARSE_B", "-0.1"),
        ("RAG_ENGINE_SPARSE_B", "inf"),
        ("RAG_ENGINE_SPARSE_AVG_LEN", "0"),
        ("RAG_ENGINE_SPARSE_AVG_LEN", "inf"),
        ("RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH", "0"),
    ],
)
def test_sparse_parameters_out_of_range_are_refused(name, raw):
    with pytest.raises(ConfigError, match=f"{name}="):
        Settings.from_env({name: raw})


@pytest.mark.parametrize("name", ["RAG_ENGINE_SPARSE_K", "RAG_ENGINE_SPARSE_B", "RAG_ENGINE_SPARSE_AVG_LEN"])
def test_sparse_numbers_that_are_not_numbers_are_refused(name):
    with pytest.raises(ConfigError, match=f"{name}=.*not a number"):
        Settings.from_env({name: "much"})


def test_sparse_token_max_length_must_be_an_integer():
    with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH=.*not an integer"):
        Settings.from_env({"RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH": "4.5"})
    for value in (True, 4.0, "40"):
        with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_TOKEN_MAX_LENGTH=.*must be an integer"):
            Settings(sparse_token_max_length=value)


def test_direct_sparse_numbers_refuse_bool_and_text_and_empty_language():
    for name in ("sparse_k", "sparse_b", "sparse_avg_len"):
        for value in (True, "1.0"):
            with pytest.raises(ConfigError, match="must be a number"):
                Settings(**{name: value})
    with pytest.raises(ConfigError, match="RAG_ENGINE_SPARSE_LANGUAGE=.*must not be empty"):
        Settings(sparse_language=" ")
    assert Settings(sparse_k=2, sparse_b=1, sparse_avg_len=100).sparse_k == 2
