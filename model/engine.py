"""Inference interface. The backend only talks to this, never to model internals."""

MODEL_NAME = "Yery 3.5"


class ModelNotReady(Exception):
    """Raised until a trained checkpoint is available."""


def is_ready() -> bool:
    return False


def generate(messages: list[dict]) -> str:
    raise ModelNotReady(f"{MODEL_NAME} has not been trained yet.")
