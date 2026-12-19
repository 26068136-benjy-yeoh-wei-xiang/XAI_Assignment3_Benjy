"""Evaluate corner and equal-area central masks on the four shared XAI cases."""
import torch

from utils import explanation_parser, image_tensor, plt, read_image, shared_cases, write_csv


def variants(image):
    """Compare masks at two scales with two replacement intensities."""
    yield "original", 0, "none", image
    for size in (22, 34):
        for fill_name, fill in (("black", 0.0), ("mean", float(image.mean()))):
            corners = image.clone()
            for y in (0, 224 - size):
                for x in (0, 224 - size):
                    corners[:, y:y + size, x:x + size] = fill
            yield "corners", size, fill_name, corners
            central = image.clone()
            start = 112 - size
            central[:, start:start + 2 * size, start:start + 2 * size] = fill
            yield "central", size, fill_name, central


def main():
    args = explanation_parser(__doc__).parse_args()
    model, device, cases, folder = shared_cases(args)
    rows = []
    fig, axes = plt.subplots(len(cases), 3, figsize=(8.5, 2.5 * len(cases)),
                             layout="constrained", squeeze=False)
    for index, case in enumerate(cases):
        image = image_tensor(read_image(args.data / case["file"]))
        samples = list(variants(image))
        with torch.inference_mode():
            batch = torch.stack([v[3] for v in samples]).to(device)
            probabilities = model(batch).flatten().sigmoid().cpu().tolist()
        original = probabilities[0]
        for (region, size, fill, _), probability in zip(samples, probabilities):
            rows.append(dict(case=case["outcome"], file=case["file"], region=region,
                             size=size, fill=fill, p_pneumonia=probability,
                             delta=probability - original))
        for column, k in enumerate((0, 1, 3)):
            region, _, fill, masked = samples[k]
            ax = axes[index, column]
            ax.imshow(masked.squeeze(), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
            ax.set_title(f"{case['outcome']} {region} ({fill})\n"
                         f"P(PNEUMONIA) = {probabilities[k]:.4f}", fontsize=9)
    write_csv(folder / "occlusion_results.csv", rows,
              ["case", "file", "region", "size", "fill", "p_pneumonia", "delta"])
    fig.savefig(folder / "occlusion_examples.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
