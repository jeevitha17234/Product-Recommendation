from tqdm import tqdm
import numpy as np

def precision_recall_at_k(recs, ground):
    if len(recs) == 0:
        return 0.0, 0.0
    hit = 1.0 if ground in recs else 0.0
    precision = hit/len(recs)
    recall = hit
    return precision, recall

def map_at_k(recs, ground):
    if ground not in recs:
        return 0.0
    return 1.0/(recs.index(ground)+1)

def evaluate_holdout(train_df, test_df, svd, R, uid_to_row, item_to_col, user_means, item_item_cos, TOP_N=10):
    users_eval = sorted(set(test_df.UserId.astype(str)) & set(train_df.UserId.astype(str)))
    prec_list, rec_list, map_list = [], [], []
    all_items = list(item_to_col.keys())
    from recommender.recommend import recommend
    DEFAULT_MEAN = float(train_df.Rating.mean())
    for u in tqdm(users_eval, desc='Evaluating'):
        top = recommend(u, all_items, uid_to_row, all_items, svd, DEFAULT_MEAN, R, item_item_cos, user_means, alpha=0.6, n=TOP_N)
        rec_items = [pid for pid, _ in top]
        g = test_df.set_index('UserId')['ProductId'].astype(str).to_dict().get(u)
        p,r = precision_recall_at_k(rec_items, g)
        m = map_at_k(rec_items, g)
        prec_list.append(p); rec_list.append(r); map_list.append(m)
    print(f"Precision@{TOP_N}: {np.mean(prec_list):.4f}") 
    print(f"Recall@{TOP_N}: {np.mean(rec_list):.4f}") 
    print(f"MAP@{TOP_N}: {np.mean(map_list):.4f}") 
