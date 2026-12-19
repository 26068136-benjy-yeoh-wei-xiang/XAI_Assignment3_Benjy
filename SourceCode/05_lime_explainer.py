"""Explain the same VGG16 predictions using LIME image superpixels."""
import numpy as np
import torch
from lime import lime_image
from skimage.segmentation import mark_boundaries, slic

from utils import case_title, explanation_parser, plt, read_image, shared_cases


def segment(image):
    return slic(image, n_segments=70, compactness=10, start_label=0)


def main():
    parser = explanation_parser(__doc__)
    parser.add_argument("--samples", type=int, default=1000)
    args = parser.parse_args()
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    model, device, cases, folder = shared_cases(args)

    @torch.inference_mode()
    def predict(images):
        gray = np.asarray(images, dtype=np.float32).mean(axis=-1) / 255
        tensor = torch.from_numpy(gray.copy()).unsqueeze(1).to(device)
        p = model(tensor).flatten().sigmoid().cpu().numpy()
        return np.column_stack((1 - p, p))

    for case in cases:
        gray = np.asarray(read_image(args.data / case["file"]))
        rgb = np.repeat(gray[..., None], 3, axis=2)
        target = case["explained_class"]
        result = lime_image.LimeImageExplainer(random_state=args.seed).explain_instance(
            rgb, predict, labels=(target,), top_labels=None, hide_color=0,
            num_samples=args.samples, batch_size=8, segmentation_fn=segment,
            random_seed=args.seed, num_features=10,
        )
        values = np.zeros(int(result.segments.max()) + 1)
        for index, weight in result.local_exp[target]:
            values[index] = weight
        signed = values[result.segments]
        limit = max(float(np.abs(signed).max()), 1e-8)
        fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
        ax = axes.ravel()
        positives = signed.clip(min=0)
        ax[0].imshow(gray, cmap="gray")
        ax[1].imshow(gray, cmap="gray")
        ax[1].imshow(positives, cmap="Reds", vmin=0, vmax=limit,
                     alpha=0.7 * (positives > 0))
        ax[1].set_title("Supporting regions" if np.any(positives > 0)
                        else "Supporting regions (none selected)")
        # Draw boundaries separately so positive and negative regions remain distinguishable.
        ax[2].imshow(gray, cmap="gray")
        ax[2].imshow(mark_boundaries(rgb / 255.0, signed > 0, color=(0.9, 0.15, 0.15)))
        if np.any(signed < 0):
            ax[2].contour(signed < 0, levels=[0.5], colors=["#3264d6"], linewidths=0.8)
        colored = ax[3].imshow(signed, cmap="coolwarm", vmin=-limit, vmax=limit)
        ax[4].imshow(gray, cmap="gray")
        ax[4].imshow(signed, cmap="coolwarm", vmin=-limit, vmax=limit,
                     alpha=0.7 * (signed != 0))
        ax[5].imshow(mark_boundaries(rgb / 255.0, result.segments, color=(1, 0.85, 0)))
        for index, title in [(0, "Original X-ray"),
                             (2, "Selected regions (red +, blue −)"),
                             (3, "Signed LIME heatmap"),
                             (4, "LIME overlay on X-ray"),
                             (5, "Superpixel segmentation")]:
            ax[index].set_title(title)
        for panel in ax:
            panel.axis("off")
        fig.colorbar(colored, ax=[ax[3], ax[4]], shrink=0.75, label="Local surrogate weight")
        fig.suptitle(case_title(case) + f"  •  local R² {result.score:.3f}")
        fig.savefig(folder / f"lime_{case['outcome']}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
