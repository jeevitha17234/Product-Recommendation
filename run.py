from recommender.data_loader import load_ratings
from recommender.models import build_sparse_matrix, train_svd_if_available, compute_item_item_cosine
from recommender.recommend import recommend_demo
from recommender.evaluate import evaluate_holdout
from recommender.visualize import plot_basic_eda, plot_item_similarity, plot_latent_clusters

def main():
    ratings = load_ratings('ratings.csv')
    plot_basic_eda(ratings)
    train_df, test_df = ratings_split_train_test(ratings)
    R, uid_to_row, item_to_col, user_means = build_sparse_matrix(train_df)
    svd = train_svd_if_available(train_df)
    item_item_cos = compute_item_item_cosine(R, user_means)
    evaluate_holdout(train_df, test_df, svd, R, uid_to_row, item_to_col, user_means, item_item_cos)
    plot_item_similarity(train_df, item_to_col, item_item_cos)
    plot_latent_clusters(R)
    recommend_demo(train_df, svd, R, uid_to_row, item_to_col, user_means, item_item_cos)

if __name__ == '__main__':
    main()
