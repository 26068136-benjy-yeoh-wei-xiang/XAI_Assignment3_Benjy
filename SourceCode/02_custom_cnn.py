"""Train and evaluate a five-block convolutional network."""
from torch import nn

from utils import neural_parser, train_and_evaluate


def custom_cnn():
    layers = []
    channels = (1, 32, 64, 64, 128, 256)
    dropout = (0, 0.1, 0, 0.2, 0.2)
    for input_channels, filters, rate in zip(channels, channels[1:], dropout):
        layers.extend([nn.Conv2d(input_channels, filters, 3, padding=1),
                       nn.BatchNorm2d(filters), nn.ReLU()])
        if rate:
            layers.append(nn.Dropout2d(rate))
        layers.append(nn.MaxPool2d(2, padding=1))
    layers.extend([nn.Flatten(), nn.Linear(256 * 8 * 8, 128), nn.ReLU(),
                   nn.Dropout(0.2), nn.Linear(128, 1)])
    return nn.Sequential(*layers)


if __name__ == "__main__":
    args = neural_parser(__doc__).parse_args()
    train_and_evaluate(args, custom_cnn, "custom_cnn", "Custom CNN")
