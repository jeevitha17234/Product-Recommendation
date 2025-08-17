import numpy as np
import math

def svd_predict_wrapper(svd, user_id, item_id, default_mean):
    if svd is None:
        return default_mean
    try:
        return svd.predict(user_id, item_id).est
    except Exception:
        return default_mean

def item_item_scores(uid_to_row, all_items, R_centered, item_item_cos, user_id):
    if user_id not in uid_to_row:
        return {}
    u = uid_to_row[user_id]
    start, end = R_centered.indptr[u], R_centered.indptr[u+1]
    rated_cols = R_centered.indices[start:end]
    rated_vals = R_centered.data[start:end]
    if len(rated_cols) == 0:
        return {}
    sim_sub = item_item_cos[:, rated_cols]
    scores = sim_sub @ rated_vals
    denom = np.abs(sim_sub).sum(axis=1).A.ravel() + 1e-8
    scores = np.array(scores).ravel() / denom
    # user mean must be provided by caller to add back; here we skip
    return scores

def recommend(user_id, candidates, uid_to_row, all_items, svd, DEFAULT_MEAN, R_centered, item_item_cos, user_means, alpha=0.6, n=10):
    already = set()
    if user_id in uid_to_row:
        # reconstruct already from row nonzeros
        u = uid_to_row[user_id]
        already = set([all_items[i] for i in R_centered[u].indices])
    ii_scores_map = {}
    if user_id in uid_to_row:
        scores_arr = item_item_scores(uid_to_row, all_items, R_centered, item_item_cos, user_id)
        # map array to item ids
        ii_scores_map = {all_items[i]: float(scores_arr[i] + user_means[uid_to_row[user_id]]) for i in range(len(all_items))}
    scores = {}
    for pid in candidates:
        if pid in already:
            continue
        s_svd = svd_predict_wrapper(svd, user_id, pid, DEFAULT_MEAN)
        s_ii = ii_scores_map.get(pid, math.nan)
        parts, weights = [], []
        if not np.isnan(s_svd):
            parts.append(s_svd); weights.append(alpha)
        if not np.isnan(s_ii):
            parts.append(s_ii); weights.append(1-alpha)
        if not parts:
            continue
        score = np.dot(parts, weights)/sum(weights)
        scores[pid] = score
    top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    return top

def recommend_demo(train_df, svd, R, uid_to_row, item_to_col, user_means, item_item_cos):
    all_items = list(item_to_col.keys())
    DEFAULT_MEAN = float(train_df.Rating.mean())
    import random
    users = train_df.UserId.astype(str).unique()
    u = random.choice(users)
    top = recommend(u, all_items, uid_to_row, all_items, svd, DEFAULT_MEAN, R, item_item_cos, user_means, alpha=0.6, n=10)
    print(f"Top recommendations for user {u}:") 
    for pid, sc in top:
        print(pid, f"{sc:.2f}")
