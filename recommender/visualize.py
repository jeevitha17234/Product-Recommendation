import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.decomposition import TruncatedSVD

def plot_basic_eda(ratings):
    plt.figure(figsize=(6,4))
    sns.countplot(x='Rating', data=ratings)
    plt.title('Ratings distribution'); plt.tight_layout(); plt.show()
    user_activity = ratings.groupby('UserId').size()
    plt.figure(figsize=(6,4))
    sns.histplot(user_activity, bins=30, kde=True)
    plt.title('User activity (ratings per user)'); plt.tight_layout(); plt.show()

def plot_item_similarity(train_df, item_to_col, item_item_cos):
    item_pop = train_df.groupby('ProductId').size().sort_values(ascending=False)
    popular_items = item_pop.head(25).index.astype(str)
    pop_idx = [item_to_col[i] for i in popular_items if i in item_to_col]
    if len(pop_idx)>1:
        sim_sub = item_item_cos[pop_idx][:, pop_idx].toarray()
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.figure(figsize=(8,7))
        sns.heatmap(sim_sub, xticklabels=popular_items[:len(pop_idx)], yticklabels=popular_items[:len(pop_idx)], cmap='coolwarm')
        plt.title('Item-Item Cosine Similarity (popular items)'); plt.tight_layout(); plt.show()

def plot_latent_clusters(R):
    if R.shape[1] >= 2:
        svd = TruncatedSVD(n_components=2, random_state=42)
        emb = svd.fit_transform(R.T)
        plt.figure(figsize=(7,6))
        plt.scatter(emb[:,0], emb[:,1], alpha=0.7, s=8)
        plt.title('Product clusters in latent space'); plt.tight_layout(); plt.show()
