"""Shared dataset selection for inference and standalone visualization entries."""

from pathlib import Path

import yaml

from ..dataset_io.formats import validate_dataset_type
from .paths import CONFIG_ROOT, PROJECT_ROOT

DEFAULT_DATA_CONFIG = CONFIG_ROOT / "data.yaml"
DATA_KEYS = frozenset(("dataset_type", "in_traj_folder"))
REFERENCE_PATH_KEYS = frozenset(("processed_root", "processed_traj_folder"))


def validate_data_settings(settings):
    dataset_type = settings["dataset_type"]
    if not isinstance(dataset_type, str):
        raise TypeError("dataset_type must be PanoData or SelfData")
    validate_dataset_type(dataset_type)
    value = settings["in_traj_folder"]
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("in_traj_folder must be a nonempty path to one trajectory")
    settings["in_traj_folder"] = (PROJECT_ROOT / Path(value).expanduser()).resolve()


def load_data_settings(path=DEFAULT_DATA_CONFIG, *, overrides=None):
    try:
        settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid data config {path}: {exc}") from exc
    if not isinstance(settings, dict):
        raise TypeError("Data config must be a YAML mapping")
    unknown = settings.keys() - DATA_KEYS - REFERENCE_PATH_KEYS
    missing = DATA_KEYS - settings.keys()
    if unknown or missing:
        raise ValueError(
            f"Data config keys: missing={sorted(missing)}, unknown={sorted(unknown, key=str)}"
        )
    if overrides is not None:
        settings.update(
            (key, overrides[key]) for key in DATA_KEYS if overrides.get(key) is not None
        )
    validate_data_settings(settings)
    for key in REFERENCE_PATH_KEYS:
        value = settings.get(key)
        if value is not None:
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"{key} must be a nonempty path")
            settings[key] = PROJECT_ROOT / Path(value).expanduser()
    return settings


def validate_algorithm_data_keys(settings):
    duplicated = settings.keys() & DATA_KEYS
    if duplicated:
        raise ValueError(
            f"Move {sorted(duplicated)} from the algorithm config to data.yaml or --data-config"
        )
