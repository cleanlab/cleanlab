import numpy as np
import pytest

from cleanlab.internal.util import clip_values


def test_clip_values_accepts_python_list():
    res = clip_values([0.05, 0.95], low=0.1, high=0.9)
    assert np.allclose(np.sum(res), 1.0)
    assert (res >= 0.0).all()

    with pytest.raises(TypeError, match="had shape"):
        clip_values([[0.5, 0.5]])
