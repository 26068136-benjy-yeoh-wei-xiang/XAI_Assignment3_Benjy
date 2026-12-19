"""Explain each selected VGG16 prediction with class-specific Grad-CAM."""
import numpy as np
import torch
import torch.nn.functional as F

from utils import case_title, explanation_parser, image_tensor, plt, read_image, shared_cases


def gradcam(model, image, target):
    activation = None

    def capture(_module, _inputs, output):
        nonlocal activation
        activation = output

    handle = model.features[28].register_forward_hook(capture)
    try:
        logit = model(image).reshape(())
        score = logit if target == 1 else -logit
        gradient, = torch.autograd.grad(score, activation)
    finally:
        handle.remove()
    cam = (gradient.mean(dim=(2, 3), keepdim=True) * activation).sum(dim=1, keepdim=True).relu()
    cam = F.interpolate(cam.detach(), size=image.shape[-2:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    return cam / cam.max() if cam.max() > 0 else cam


def main():
    args = explanation_parser(__doc__).parse_args()
    model, device, cases, folder = shared_cases(args)
    for case in cases:
        image = read_image(args.data / case["file"])
        heatmap = gradcam(model, image_tensor(image).unsqueeze(0).to(device), case["explained_class"])
        fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout="constrained")
        axes[0].imshow(image, cmap="gray")
        colored = axes[1].imshow(heatmap, cmap="turbo", vmin=0, vmax=1)
        axes[2].imshow(image, cmap="gray")
        axes[2].imshow(heatmap, cmap="turbo", alpha=np.float32(0.65) * heatmap, vmin=0, vmax=1)
        for ax, title in zip(axes, ["Original", "Positive Grad-CAM", "Overlay"]):
            ax.set_title(title)
            ax.axis("off")
        fig.colorbar(colored, ax=axes[1:], shrink=0.65, label="Within-image intensity")
        fig.suptitle(case_title(case))
        fig.savefig(folder / f"gradcam_{case['outcome']}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    main()
