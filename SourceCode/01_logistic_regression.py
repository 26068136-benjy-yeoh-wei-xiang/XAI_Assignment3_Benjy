"""Train and evaluate a linear baseline on grayscale pixel intensities."""
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from utils import ChestXray, SIZE, common_parser, evaluate, prep, seed_everything


def as_matrix(dataset):
    images = np.empty((len(dataset), SIZE * SIZE), dtype=np.float32)
    labels = np.empty(len(dataset), dtype=np.int64)
    paths = []
    for index in range(len(dataset)):
        image, label, path = dataset[index]
        images[index] = image.numpy().ravel()
        labels[index] = label
        paths.append(path)
    return images, labels, paths


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--max-iter", type=int, default=1000)
    args = parser.parse_args()
    seed_everything(args.seed)
    rows = prep(args)
    output = args.output / "logistic_regression"
    output.mkdir(exist_ok=True)
    x, y, _ = as_matrix(ChestXray(args.data, rows["train"], augment=True))
    model = LogisticRegression(solver="lbfgs", max_iter=args.max_iter, random_state=args.seed)
    print(f"Training logistic regression on {x.shape[0]} samples and {x.shape[1]} features", flush=True)
    model.fit(x, y)
    del x, y
    joblib.dump(model, output / "model.joblib")
    x_test, y_test, paths = as_matrix(ChestXray(args.data, rows["test"]))
    evaluate(output, y_test, model.predict_proba(x_test)[:, 1], paths, "Logistic regression")


if __name__ == "__main__":
    main()
