import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from params import ncv 

# ----------------------------------------------------------------------------
# 1. REGRESSING OUT CONTRAST
# ----------------------------------------------------------------------------

# Building a custom scikit transformer to regress out the contrast from data
# This transformer regresses out stimulus contrast from source-space MEG 
# features (STCs) inside each cross-validation fold.
# n_features : int or None (default=None)
# is the number of source-space feature columns (n_vertices * n_times_in_window)
class RegressOutContrast(BaseEstimator, TransformerMixin):

    # Scikit pipelines only allow a single arry to be passed. 
    # Prior to calling the pipeline, we horizontally stack the 2D flattened STC features 
    # and the 1D contrast vector using: np.column_stack([X_features, contrast_pair]).
    # self.n_features defines the column index where the brain features end and the 
    # appended contrast column begins, so the transformer can split them apart and strip 
    # the contrast column before passing the cleaned STC data to the classifier.
    def __init__(self, n_features=None):
        self.n_features = n_features

    ## Training

    def fit(self, X, y=None):
        # Determining splitting column
        # if not given it will be the last column
        split_idx = self.n_features if self.n_features is not None else X.shape[1] - 1

        # Separate MEG stcs features and contrast splitting X matix at cutting point defined above
        # This is the number of features (vertices' source time courses x time points)
        stcs_features = X[:, :split_idx]
        contrast = X[:, split_idx]

        # Design matrix X for this regression model, so only including contrast elements.
        # First column of ones is the intercept, the other is the slope
        self.X_design_ = np.column_stack([
            np.ones(len(contrast), dtype=X.dtype),
            contrast
        ])

        # Fit OLS regression using TRAINING data only (finding beta values that best 
        # predict the stcs given the design matrix X) 
        # Finds beta_ of shape (2, n_features) that best predicts stc_features from contrast:
        # self.beta_[0] = intercept per vertex-timepoint feature (1, n_features)
        # self.beta_[1] = contrast slope per vertex-timepoint feature (1, n_features)
        self.beta_ = np.linalg.lstsq(
            self.X_design_,
            stcs_features,
            rcond=None
        )[0]

        return self
        # Here regression is performed and coefficients determined using only training data
        # Scikit transformers must ALWAYS return self

    ## Extracting residuals   

    def transform(self, X):
        split_idx = self.n_features if self.n_features is not None else X.shape[1] - 1
        stcs_features = X[:, :split_idx]
        contrast = X[:, split_idx]

        # Extract the slope coefficients (row 1 of beta coeff)
        # self.beta_[0] is the intercept, self.beta_[1] is the slope for each sensor
        slope = self.beta_[1]

        # Calculating the contrast-driven signal component
        # Reshaping contrast to (n_trials, 1) to multiplicate across all features
        # Issue is contrast contains all values N, the slope is cut at features level
        # so contains less values S.  S<N
        # First I add an empty axis to make the "contrasts)vector a column vector 
        # Then the broadcasting operator * streches the contrast horizontally making it
        # contrast (N X S) and slope vertically (N x S). So they can be multiplied to generate a
        # (N x S) matrix containing the effect of contrast on each of the features 
        # In resulting matrix, containing the contrast effects 
        # element ij = c(i) beta1(j) contrast effect at trial i for sensor j
        contrast_effect = contrast[:, np.newaxis] * slope

        # Subtracting only the contrast effect, preserving the baseline signal (intercept)
        stcs_corrected = stcs_features - contrast_effect

        return stcs_corrected
    

# ----------------------------------------------------------------------------
# 2. Within Subject Cross Validation utils
# ---------------------------------------------------------------------------- 

# Minimum number of data to perform analysis for each PAS level
MIN_NUM = 40

# Initializing standardizationm object to make each
# feature have 0 Mu nand unit sigma (unit vartiance as well)
# z = (x-mean)/Standard Deviation 
SCALER = StandardScaler()

# Inverse regularization strength constant
C1 = 1.0

# shuffle the samples before splitting them.
Kfold = StratifiedKFold(ncv, shuffle=True, random_state=42)



