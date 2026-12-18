import numpy as np
import pandas as pd
import pytest

import spacephyml.datasets.general.mms as mms_dataset
from spacephyml.datasets.general.mms import ExternalMMSData

FILENAME = 'mms1_fpi_fast_l2_dis-dist_20171129160000_v3.4.0.cdf'
FILE_EPOCHS = np.array([100, 200, 300, 400])
FILE_VARS = np.arange(8).reshape(4, 2)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    def make(epochs, cache=True):
        monkeypatch.setattr(mms_dataset, 'missing_files',
                            lambda files, rootdir: [])
        monkeypatch.setattr(mms_dataset, 'read_cdf_file',
                            lambda path, variables: {'var': FILE_VARS,
                                                     'epoch': FILE_EPOCHS})
        path = tmp_path / 'dataset.csv'
        pd.DataFrame({'label': np.arange(len(epochs)),
                      'epoch': epochs,
                      'file 0': FILENAME,
                      'var_name 0': 'var',
                      'epoch 0': epochs}).to_csv(path, index=False)
        return ExternalMMSData(str(path), rootdir=str(tmp_path), cache=cache,
                               return_epoch=False)
    return make


def test_cached_lookup_returns_sample_at_epoch(dataset):
    ds = dataset([300, 100])
    var, label = ds[0]
    np.testing.assert_array_equal(var, FILE_VARS[2])
    assert label == 0
    assert ds.dataset['index 0'].values[0] == 2

    var, label = ds[0]
    np.testing.assert_array_equal(var, FILE_VARS[2])

    var, label = ds[1]
    np.testing.assert_array_equal(var, FILE_VARS[0])


def test_cached_lookup_missing_epoch(dataset):
    ds = dataset([250])
    with pytest.raises(ValueError, match='found 0'):
        ds[0]
