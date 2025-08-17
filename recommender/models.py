import warnings
import numpy as np
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

HAS_SURPRISE = True
try:
    from surprise import Dataset, Reader, SVD
except Exception:
    HAS_SURPRISE = False
    warnings.warn('surprise not installed; SVD will be unavailable')

def build_sparse_matrix(train_df):
    all_users = train_df.UserId.astype(str).unique()
    all_items = train_df.ProductId.astype(str).unique()
    uid_to_row = {u:i for i,u in enumerate(all_users)}
    item_to_col = {p:j for j,p in enumerate(all_items)}
    rows = train_df.UserId.map(uid_to_row).values
    cols = train_df.ProductId.map(item_to_col).values
    vals = train_df.Rating.astype(float).values
    R = sparse.csr_matrix((vals, (rows, cols)), shape=(len(all_users), len(all_items)))
    # user means
    user_means = np.divide(np.array(R.sum(axis=1)).ravel(),
                           (R!=0).sum(axis=1).A.ravel(),
                           out=np.zeros(R.shape[0]),
                           where=((R!=0).sum(axis=1).A.ravel())!=0)
    R_centered = R.copy().astype(float)
    for i in range(R_centered.shape[0]):
        start, end = R_centered.indptr[i], R_centered.indptr[i+1]
        R_centered.data[start:end] -= user_means[i]
    return R, uid_to_row, item_to_col, user_means, R_centered

def train_svd_if_available(train_df):
    if not HAS_SURPRISE:
        return None
    reader = Reader(rating_scale=(float(train_df.Rating.min()), float(train_df.Rating.max())))
    data = Dataset.load_from_df(train_df[['UserId','ProductId','Rating']], reader)
    trainset = data.build_full_trainset()
    svd = SVD(n_factors=50, n_epochs=20, biased=True, random_state=42)
    svd.fit(trainset)
    return svd

def compute_item_item_cosine(R_centered, dense=False):
    # R_centered expected shape (n_users, n_items)
    # compute item-item cosine on sparse matrix
    return cosine_similarity(R_centered.T, dense_output=dense)
