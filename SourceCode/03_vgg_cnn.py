"""Fine-tune an ImageNet-pretrained VGG16 with a grayscale input layer."""
from utils import make_vgg, neural_parser, train_and_evaluate


if __name__ == "__main__":
    args = neural_parser(__doc__).parse_args()
    train_and_evaluate(args, lambda: make_vgg(pretrained=True), "vgg16", "VGG16")
