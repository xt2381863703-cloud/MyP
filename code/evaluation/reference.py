"""Select a reference loader only after an RF prediction has been finalized."""

from pathlib import Path

from ..config.evaluation import EVALUATION_DEFAULTS
from ..dataset_io.formats import raw_dataset_folder


def reference_method(args):
    return (
        "selfdata_raw_lidar_local_pca"
        if getattr(args, "dataset_type", "PanoData") == "SelfData"
        else "panoradar_original_training_range_gradient"
    )


def create_reference(args, *, azimuth_columns=512):
    raw_folder = Path(args.in_traj_folder)
    if getattr(args, "dataset_type", "PanoData") == "SelfData":
        from .self_lidar import SelfLidarReference

        settings = {
            key: getattr(args, key, value) for key, value in EVALUATION_DEFAULTS.items()
        }
        return SelfLidarReference(
            raw_folder,
            args.min_range,
            args.max_range,
            azimuth_columns=azimuth_columns,
            **settings,
        )
    from .lidar import TrainingLidarReference

    processed = getattr(args, "processed_traj_folder", None)
    if processed is not None:
        processed = Path(processed).resolve()
    else:
        raw_root = raw_dataset_folder(raw_folder)
        if raw_root is None:
            raise ValueError(
                "Set processed_traj_folder in data.yaml for PanoData trajectories "
                "outside the raw directory layout"
            )
        processed_root = getattr(args, "processed_root", None)
        if processed_root is None:
            processed_root = raw_root.parent / "processed"
        processed = Path(processed_root) / raw_folder.relative_to(raw_root)
    return TrainingLidarReference(raw_folder, processed)
