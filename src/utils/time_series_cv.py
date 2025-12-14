import numpy as np
from typing import List, Tuple, Generator, Optional
from sklearn.model_selection._split import _BaseKFold
from sklearn.utils import indexable

class TimeSeriesSplit(_BaseKFold):
    """Time Series cross-validator with walk-forward validation.
    
    This cross-validation object is a variation of TimeSeriesSplit that uses
    walk-forward validation, where the training set grows over time and the
    test set is always the next period.
    
    Parameters
    ----------
    n_splits : int, default=5
        Number of splits. Must be at least 2.
    gap : int, default=0
        Number of samples to exclude from the end of each train set before
        the test set.
    test_size : int, default=None
        Number of samples in each test set. If None, it will be set to
        n_samples // (n_splits + 1).
    
    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[1, 2], [3, 4], [1, 2], [3, 4], [1, 2], [3, 4]])
    >>> y = np.array([1, 2, 3, 4, 5, 6])
    >>> tscv = TimeSeriesSplit(n_splits=3)
    >>> for train_index, test_index in tscv.split(X):
    ...    print("TRAIN:", train_index, "TEST:", test_index)
    ...    X_train, X_test = X[train_index], X[test_index]
    ...    y_train, y_test = y[train_index], y[test_index]
    TRAIN: [0] TEST: [1]
    TRAIN: [0 1] TEST: [2]
    TRAIN: [0 1 2] TEST: [3]
    """
    
    def __init__(self, n_splits=5, gap=0, test_size=None):
        super().__init__(n_splits, shuffle=False, random_state=None)
        self.gap = gap
        self.test_size = test_size
    
    def split(self, X, y=None, groups=None):
        """Generate indices to split data into training and test set.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data, where n_samples is the number of samples
            and n_features is the number of features.
        y : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
        groups : array-like of shape (n_samples,)
            Always ignored, exists for compatibility.
            
        Yields
        ------
        train : ndarray
            The training set indices for that split.
        test : ndarray
            The testing set indices for that split.
        """
        X, y, groups = indexable(X, y, groups)
        n_samples = len(X)
        
        if self.n_splits > n_samples:
            raise ValueError(
                (f"Cannot have number of splits (n_splits={self.n_splits}) "
                 f"greater than the number of samples (n_samples={n_samples}).")
            )
        
        if self.test_size is None:
            test_size = n_samples // (self.n_splits + 1)
        else:
            test_size = self.test_size
        
        # Make sure we have enough samples for the given split parameters
        if test_size * self.n_splits > n_samples:
            raise ValueError(
                (f"Cannot have number of splits (n_splits={self.n_splits}) "
                 f"with test_size={test_size} and n_samples={n_samples}. "
                 f"Reduce n_splits or test_size.")
            )
        
        indices = np.arange(n_samples)
        
        # Generate the starting indices for each test set
        test_starts = range(
            n_samples - self.n_splits * test_size,
            n_samples,
            test_size
        )
        
        for test_start in test_starts:
            train_end = test_start - self.gap
            if train_end <= 0:
                # Skip this split if there's not enough data for training
                continue
                
            train_indices = indices[:train_end]
            test_indices = indices[test_start:test_start + test_size]
            
            yield train_indices, test_indices


def walk_forward_split(
    X, 
    y=None, 
    initial_train_size: int = None, 
    test_size: int = 1,
    step: int = 1
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """Walk-forward time series cross-validation generator.
    
    This generator provides train/test indices to split time series data into
    training and testing sets, where the training set grows over time and the
    test set is always the next period.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Training data, where n_samples is the number of samples
        and n_features is the number of features.
    y : array-like, shape (n_samples,), optional
        The target variable for supervised learning problems.
    initial_train_size : int
        Number of samples in the initial training set.
    test_size : int, default=1
        Number of samples in each test set.
    step : int, default=1
        Number of samples to advance the window by in each iteration.
        
    Yields
    ------
    train : ndarray
        The training set indices for that split.
    test : ndarray
        The testing set indices for that split.
    """
    n_samples = len(X)
    
    if initial_train_size is None:
        initial_train_size = n_samples // 2
    
    if initial_train_size + test_size > n_samples:
        raise ValueError(
            f"The sum of initial_train_size ({initial_train_size}) and "
            f"test_size ({test_size}) must be smaller than the number of "
            f"samples ({n_samples})."
        )
    
    indices = np.arange(n_samples)
    
    for i in range(initial_train_size, n_samples - test_size + 1, step):
        train_indices = indices[:i]
        test_indices = indices[i:i + test_size]
        
        yield train_indices, test_indices


def time_series_train_test_split(
    X, 
    y=None, 
    test_size: float = 0.2,
    gap: int = 0,
    return_indices: bool = False
):
    """Split time series data into training and testing sets.
    
    This is a convenience function that splits time series data into training
    and testing sets while preserving the temporal order of the data.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Training data, where n_samples is the number of samples
        and n_features is the number of features.
    y : array-like, shape (n_samples,), optional
        The target variable for supervised learning problems.
    test_size : float or int, default=0.2
        If float, should be between 0.0 and 1.0 and represent the proportion
        of the dataset to include in the test split. If int, represents the
        absolute number of test samples.
    gap : int, default=0
        Number of samples to exclude from the end of the train set before
        the test set.
    return_indices : bool, default=False
        If True, returns the indices used for the split instead of the data.
        
    Returns
    -------
    X_train : array-like, shape (n_train_samples, n_features)
        Training data.
    X_test : array-like, shape (n_test_samples, n_features)
        Testing data.
    y_train : array-like, shape (n_train_samples,), optional
        Training target. Returned only if y is not None.
    y_test : array-like, shape (n_test_samples,), optional
        Testing target. Returned only if y is not None.
    train_indices : array-like, optional
        Training indices. Returned only if return_indices is True.
    test_indices : array-like, optional
        Testing indices. Returned only if return_indices is True.
    """
    n_samples = len(X)
    
    if isinstance(test_size, float):
        if not 0.0 < test_size < 1.0:
            raise ValueError(
                f"test_size={test_size} should be between 0.0 and 1.0 or an integer."
            )
        test_size = int(n_samples * test_size)
    
    if test_size <= 0 or test_size >= n_samples:
        raise ValueError(
            f"test_size={test_size} should be between 1 and {n_samples - 1}."
        )
    
    if gap < 0:
        raise ValueError("gap must be non-negative.")
    
    train_size = n_samples - test_size - gap
    
    if train_size <= 0:
        raise ValueError(
            f"The sum of test_size ({test_size}) and gap ({gap}) must be "
            f"smaller than the number of samples ({n_samples})."
        )
    
    train_indices = np.arange(train_size)
    test_indices = np.arange(train_size + gap, n_samples)
    
    if return_indices:
        if y is None:
            return train_indices, test_indices
        else:
            return train_indices, test_indices, y is not None
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    
    if y is None:
        return X_train, X_test
    
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test
