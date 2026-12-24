import numpy as np
import pytest

from cleanlab.datalab.internal.model_outputs import MultiLabelPredProbs


def test_multilabel_pred_probs_validate_formats_ndim_and_rejects_empty():
    with pytest.raises(ValueError, match="got 1D array instead"):
        MultiLabelPredProbs(np.array([0.1, 0.9])).validate()

    with pytest.raises(ValueError, match="non-empty"):
        MultiLabelPredProbs(np.zeros((0, 2))).validate()
