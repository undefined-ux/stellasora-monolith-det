"""Internal model path resolution and Hugging Face Hub download helpers."""

from pathlib import Path

REPO_ID = "undefined-ux/stellasora-tower-ui-detection-dfine"
FILENAME = "model/dfine_n_stellasora.onnx"
REVISION = "e3790fb4b10e5c84971f5831d0e6273a4420ef96"


def resolve_model(
    model_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
) -> Path:
    """Resolve a local ONNX model path or download the default Hub checkpoint.

    Args:
        model_path: Optional path to a local ONNX model file. When provided,
            ``huggingface_hub`` is not imported.
        cache_dir: Optional cache directory forwarded to ``hf_hub_download``.
        local_files_only: If ``True``, avoid network access and only use cached files.

    Returns:
        Path to an existing ONNX model file.

    Raises:
        FileNotFoundError: If ``model_path`` is provided but does not exist.
    """
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    # Lazy import: onnxruntime does not yet support Python 3.15, so PEP 810
    # lazy imports cannot be used here.
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=REPO_ID,
            filename=FILENAME,
            revision=REVISION,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    )
