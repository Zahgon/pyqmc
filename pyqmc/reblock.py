
import pandas as pd
import numpy as np


def reblock(df, nblocks, weights=None):
    """
    Reblock df into nblocks new blocks (nblocks is the length of the returned data)

    :param df: data to reblock
    :type df: pandas DataFrame, Series, or numpy array
    :param nblocks: number of resulting blocks
    :type nblocks: int
    :param weights: weights used to average data
    :type weights: pandas Series or numpy array
    :return: reblocked data
    :rtype: same as input df
    """

    if isinstance(df, pd.Series):
        return reblock_series(df, nblocks, weights)
    elif isinstance(df, pd.DataFrame):
        return reblock_dataframe(df, nblocks, weights)
    elif isinstance(df, np.ndarray):
        return reblock_array(df, nblocks, weights)
    else:
        raise TypeError("type {0} not recognized by reblock".format(type(df)))


def reblock_array(df, nblocks, weights=None):
    """
    Reblock df into nblocks new blocks

    :param df: data to reblock
    :type df: numpy array-like
    :param nblocks: number of resulting blocks
    :type nblocks: int
    :param weights: weights used to average data
    :type weights: array
    :return: reblocked data, length nblocks
    :rtype: ndarray
    """
    if weights is None:
        weights = np.ones(len(df))
    return np.stack(_reblock(df, nblocks, weights), axis=0)


def reblock_series(df, nblocks, weights=None):
    """
    Reblock df into nblocks new blocks

    :param df: data to reblock
    :type df: pandas Series
    :param nblocks: number of resulting blocks
    :type nblocks: int
    :param weights: weights used to average data
    :type weights: pandas Series
    :return: reblocked data, length nblocks
    :rtype: pandas Series
    """
    if weights is None:
        weights = np.ones(len(df))
    return pd.Series(_reblock(df.values, nblocks, weights))


def reblock_dataframe(df, nblocks, weights=None):
    """
    Reblock df into nblocks new blocks

    :param df: data to reblock
    :type df: pandas DataFrame
    :param nblocks: number of resulting blocks
    :type nblocks: int
    :param weights: weights used to average data
    :type weights: pandas Series (single column)
    :return: reblocked data, length nblocks
    :rtype: pandas DataFrame
    """
    if weights is None:
        weights = np.ones(len(df))
    rbdf = {col: _reblock(df[col].values, nblocks, weights) for col in df.columns}
    return pd.DataFrame(rbdf)


def _reblock(array, nblocks, weights):
    """
    Helper function to reblock(); this function actually does the reblocking.
    """
    vals = np.array_split(array, nblocks, axis=0)
    weights = np.array_split(weights, nblocks, axis=0)
    return [(v.T * w.T).T.mean(axis=0) / w.mean(axis=0) for v, w in zip(vals, weights)]


def reblock_summary(df, nblocks=(16, 32, 48, 64), weights=None):
    pass


def _reblock_summary_single(df, nblocks, weights):
    pass


def optimally_reblocked(data):
    pass


def reblock_by2(df, ntimes, c=None):
    pass


def opt_block(df):
    pass


def test_reblocking():
    pass


if __name__ == "__main__":
    test_reblocking()
