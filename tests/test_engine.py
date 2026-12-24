import pytest

from model import engine


def test_untrained_model_says_so():
    assert not engine.is_ready()
    with pytest.raises(engine.ModelNotReady):
        engine.generate([{"role": "user", "content": "hi"}])
