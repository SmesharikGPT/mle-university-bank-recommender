import numpy as np
from catboost import CatBoostClassifier

from bank_reco.features import PRODUCTS, prepare_features


class ProductModel:
    def __init__(self, estimator):
        self.estimator = estimator
        metadata = estimator.get_metadata()
        self.version = metadata["version"]
        self.fit_end = metadata["fit_end"]
        self.classes = np.asarray(estimator.classes_, dtype=int)

    def score(self, frame):
        features = prepare_features(frame)
        probabilities = self.estimator.predict_proba(features, thread_count=2)
        scores = np.zeros((len(frame), len(PRODUCTS)), dtype="float32")
        scores[:, self.classes] = probabilities
        return scores


def load_model(path):
    estimator = CatBoostClassifier()
    estimator.load_model(str(path), format="cbm")
    return ProductModel(estimator)


def rank_products(scores, eligible, k=7):
    """Вернуть до k доступных продуктов в порядке оценки, дополнив выдачу -1."""
    masked = np.where(eligible, -scores, np.inf)
    ranked = np.argsort(masked, axis=1, kind="stable")[:, :k]
    return np.where(np.take_along_axis(eligible, ranked, axis=1), ranked, -1)
