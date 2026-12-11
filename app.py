from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

# Class index mapping used during Kaggle training: 0 = NORMAL, 1 = PNEUMONIA
CLASSES = ["NORMAL", "PNEUMONIA"]
MODELS_DIR = Path("models")
SAMPLES_DIR = Path("samples")

# Resize to 224x224 and convert to [0, 1] tensor; normalization happens inside Net
PREPROCESS = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])


class Net(nn.Module):
    """ResNet-18 classifier with ImageNet normalization baked into forward()."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.backbone = models.resnet18(weights=None)
        self.backbone.fc = nn.Linear(512, 2)

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)


@st.cache_resource
def load_model(path_str):
    """Load saved weights onto CPU once and keep the model cached across reruns."""
    model = Net()
    state = torch.load(path_str, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def try_load_model(filename):
    """Return (model, error_message) so missing or broken files never crash the app."""
    path = MODELS_DIR / filename
    if not path.exists():
        return None, f"Missing `{path.as_posix()}`. Add this weight file to enable predictions."
    try:
        return load_model(str(path)), None
    except Exception as exc:
        return None, f"Could not load `{path.as_posix()}`: {exc}"


def predict(model, x):
    """Run a clean forward pass without gradients and return (label, confidence)."""
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
    idx = int(probs.argmax().item())
    return CLASSES[idx], float(probs[idx].item())


def pgd(model, x, y, eps, steps=10, alpha=None):
    """White-box PGD attack: nudges pixels within [-eps, eps] to fool the model."""
    alpha = alpha or eps / 4
    x_orig = x.clone().detach()
    x_adv = (x_orig + torch.empty_like(x_orig).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        model.zero_grad(); loss.backward()
        x_adv = x_adv.detach() + alpha * x_adv.grad.sign()
        x_adv = x_orig + (x_adv - x_orig).clamp(-eps, eps)
        x_adv = x_adv.clamp(0, 1).detach()
    return x_adv


def to_display_img(tensor):
    """Convert a (1, 3, H, W) tensor in [0, 1] into a displayable uint8 RGB array."""
    arr = tensor.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)


def show_prediction(label, conf, true_label):
    """Render prediction in green when it matches true_label, red when wrong."""
    text = f"**{label}** — {conf:.1%} confidence"
    (st.success if label == true_label else st.error)(text)


def load_input_image():
    """Let the user upload an X-ray or pick one from samples/, returning a PIL image."""
    uploaded = st.file_uploader("Upload a chest X-ray (JPG or PNG)", type=["jpg", "jpeg", "png"])
    samples = sorted(
        p for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if SAMPLES_DIR.exists() else []

    source = uploaded
    if samples:
        choice = st.selectbox("Or choose a sample X-ray from samples/", ["(none)"] + [p.name for p in samples])
        if source is None and choice != "(none)":
            source = SAMPLES_DIR / choice

    if source is None:
        return None
    try:
        # Match Kaggle preprocessing: grayscale converted to 3 identical RGB channels
        return Image.open(source).convert("L").convert("RGB")
    except Exception as exc:
        st.error(f"Could not open image: {exc}")
        return None


def main():
    st.set_page_config(page_title="Redline Rx", layout="wide")
    st.title("Redline Rx")
    st.caption("Stress-testing medical AI until it breaks, then hardening it.")

    # Sidebar controls for attack budget and ground-truth label
    with st.sidebar:
        st.header("Attack Settings")
        eps_255 = st.slider("epsilon (/255)", min_value=0, max_value=8, value=2)
        true_label = st.radio("True label of the X-ray", CLASSES)
        st.markdown(
            "**How it works:**\n"
            "- **Epsilon** caps the max change per pixel (out of 255 pixel levels).\n"
            "- **PGD** takes 10 small gradient steps to push each model toward the wrong class.\n"
            "- **Baseline** is a standard ResNet-18; **Redline Rx** was adversarially trained to resist attacks."
        )

    baseline, base_err = try_load_model("baseline.pt")
    robust, rob_err = try_load_model("robust.pt")
    models_info = [("Baseline", baseline, base_err), ("Redline Rx (hardened)", robust, rob_err)]

    pil_img = load_input_image()
    if pil_img is None:
        st.info("Upload a chest X-ray (JPG/PNG) or add test images to `samples/` to get started.")
        for name, _, err in models_info:
            if err:
                st.warning(f"{name}: {err}")
    else:
        x = PREPROCESS(pil_img).unsqueeze(0)

        # Clean image and baseline vs hardened predictions side by side
        st.subheader("Clean X-ray Predictions")
        img_col, col_base, col_rob = st.columns([1, 1, 1])
        img_col.image(to_display_img(x), caption="Clean input (224x224)", use_container_width=True)

        for col, (name, model, err) in zip([col_base, col_rob], models_info):
            with col:
                st.markdown(f"**{name}**")
                if err:
                    st.warning(err)
                else:
                    label, conf = predict(model, x)
                    show_prediction(label, conf, true_label)

        # Attack each available model separately with white-box PGD
        if st.button("Run attack", type="primary"):
            eps = eps_255 / 255.0
            y = torch.tensor([CLASSES.index(true_label)], dtype=torch.long)
            st.subheader(f"White-Box PGD Attack Results (epsilon = {eps_255}/255)")

            for name, model, err in models_info:
                st.markdown(f"### {name}")
                if err:
                    st.warning(err)
                    continue

                model.eval()
                x_adv = pgd(model, x, y, eps)
                noise = x_adv - x
                vis_noise = (noise / (2 * eps) + 0.5).clamp(0, 1) if eps > 0 else torch.full_like(noise, 0.5)
                max_change = float(noise.abs().max().item() * 255)
                adv_label, adv_conf = predict(model, x_adv)

                c1, c2, c3 = st.columns(3)
                c1.image(to_display_img(x), caption="Original", use_container_width=True)
                c2.image(to_display_img(vis_noise), caption="Amplified perturbation", use_container_width=True)
                c3.image(to_display_img(x_adv), caption="Attacked image", use_container_width=True)

                show_prediction(adv_label, adv_conf, true_label)
                st.caption(f"Largest pixel change: {max_change:.2f} / 255")

    st.divider()
    st.caption("Research prototype. Not a medical device. Not for clinical use.")


if __name__ == "__main__":
    main()
