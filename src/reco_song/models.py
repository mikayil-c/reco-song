"""Define the small, course-focused model comparison."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from reco_song.config import SEED
from reco_song.data import make_preprocessor


def make_tuned_models():
    """Return the model pipelines and compact grids selected in the plan."""
    models = {
        "kNN": (
            Pipeline([
                ("preprocess", make_preprocessor(scale_numeric=True)),
                ("classifier", KNeighborsClassifier()),
            ]),
            {
                "classifier__n_neighbors": [3, 5, 11, 25, 41],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
        "Random Forest": (
            Pipeline([
                ("preprocess", make_preprocessor(scale_numeric=False)),
                ("classifier", RandomForestClassifier(random_state=SEED, n_jobs=-1)),
            ]),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [10, 20, None],
                "classifier__min_samples_leaf": [1, 3, 5],
            },
        ),
        "RBF SVM": (
            Pipeline([
                ("preprocess", make_preprocessor(scale_numeric=True)),
                ("classifier", SVC(kernel="rbf")),
            ]),
            {
                "classifier__C": [0.1, 1, 10],
                "classifier__gamma": ["scale", 0.1],
            },
        ),
    }
    return models


def make_baseline():
    """Return the most-frequent-class baseline."""
    return DummyClassifier(strategy="most_frequent")
