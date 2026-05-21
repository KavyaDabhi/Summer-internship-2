"""
KiTS23 — THE ULTIMATE V3 FUSION ENGINE
A 3-Panel A/B/C Comparison + Interactive 3D Segmentation Viewer
Fixed for older Gradio versions
"""

import os
import torch
import numpy as np
import nibabel as nib
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import label, binary_dilation
from skimage.measure import marching_cubes
import plotly.graph_objects as go
from monai.networks.nets import UNet
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd,
    ScaleIntensityRanged, ToTensord
)
from monai.inferers import sliding_window_inference

# =====================================================================
# ⚙️ DUAL-ENGINE BOOTUP
# =====================================================================
V1_PATH = "run5_best_unet.pth"
V2_PATH = "specialist_unet.pth"
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("  Initializing V3 Fusion Architecture...")
print(f"  Device : {device.type.upper()}")
print("=" * 60)

model_v1 = UNet(
    spatial_dims=3, in_channels=1, out_channels=4,
    channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
    num_res_units=2, dropout=0.1,
).to(device)
model_v1.load_state_dict(
    torch.load(V1_PATH, map_location=device, weights_only=True)
)
model_v1.eval()
print(f"  ✅ V1 loaded  ← {V1_PATH}")

model_v2 = UNet(
    spatial_dims=3, in_channels=1, out_channels=4,
    channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2),
    num_res_units=2, dropout=0.1,
).to(device)
model_v2.load_state_dict(
    torch.load(V2_PATH, map_location=device, weights_only=True)
)
model_v2.eval()
print(f"  ✅ V2 loaded  ← {V2_PATH}")

val_transforms = Compose([
    LoadImaged(keys=["image"], image_only=False),
    EnsureChannelFirstd(keys=["image"]),
    Spacingd(keys=["image"], pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
    ScaleIntensityRanged(
        keys=["image"], a_min=-79, a_max=304,
        b_min=0.0, b_max=1.0, clip=True,
    ),
    ToTensord(keys=["image"]),
])
print("  ✅ Transforms ready")
print("=" * 60)


# =====================================================================
# 🎨 2D SLICE PREVIEW
# =====================================================================
def generate_plot(slice_raw, slice_pred, title, filename):
    slice_raw_rot  = np.rot90(slice_raw)
    slice_pred_rot = np.rot90(slice_pred)

    plt.figure(figsize=(10, 10))
    plt.imshow(slice_raw_rot, cmap="gray", aspect="equal")

    overlay = np.zeros((*slice_pred_rot.shape, 4))
    overlay[slice_pred_rot == 1] = [1.0, 0.2, 0.2, 0.45]   # 🟥 kidney
    overlay[slice_pred_rot == 2] = [0.2, 1.0, 0.3, 0.60]   # 🟩 tumor
    overlay[slice_pred_rot == 3] = [0.2, 0.5, 1.0, 0.80]   # 🟦 cyst

    plt.imshow(overlay, aspect="equal")
    plt.axis("off")
    plt.title(title, color="white", backgroundcolor="#111111",
              fontsize=13, pad=10)
    plt.savefig(filename, bbox_inches="tight",
                pad_inches=0, facecolor="#0d0d0d")
    plt.close()
    return filename


# =====================================================================
# 🧊 3D MESH BUILDER
# =====================================================================
CLASS_CONFIG = {
    1: {"name": "Kidney", "color": "rgb(220, 60,  60)",  "opacity": 0.75, "step": 2},
    2: {"name": "Tumor",  "color": "rgb(50,  200, 80)",  "opacity": 0.85, "step": 1},
    3: {"name": "Cyst",   "color": "rgb(60,  140, 255)", "opacity": 0.92, "step": 1},
}

def build_3d_figure(pred_vol: np.ndarray) -> go.Figure:
    """
    Runs marching cubes per class and returns a Plotly Figure
    with one Mesh3d trace per class — fully interactive (rotate/zoom).
    """
    fig       = go.Figure()
    found_any = False

    for class_id, cfg in CLASS_CONFIG.items():
        binary = (pred_vol == class_id).astype(np.uint8)

        if binary.sum() < 50:
            print(f"  ⚠️  Class {class_id} ({cfg['name']}): "
                  f"too few voxels ({binary.sum()}) — skipping")
            continue

        step      = cfg["step"]
        binary_ds = binary[::step, ::step, ::step]

        try:
            verts, faces, _, _ = marching_cubes(
                binary_ds,
                level=0.5,
                spacing=(float(step), float(step), float(step)),
                allow_degenerate=False,
            )
        except Exception as e:
            print(f"  ⚠️  Marching cubes failed for class {class_id}: {e}")
            continue

        x, y, z = verts[:, 0], verts[:, 1], verts[:, 2]
        i, j, k = faces[:, 0], faces[:, 1], faces[:, 2]

        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z,
            i=i, j=j, k=k,
            color=cfg["color"],
            opacity=cfg["opacity"],
            name=cfg["name"],
            showlegend=True,
            flatshading=False,
            lighting=dict(
                ambient=0.45,
                diffuse=0.85,
                specular=0.35,
                roughness=0.5,
                fresnel=0.2,
            ),
            lightposition=dict(x=100, y=200, z=150),
        ))
        found_any = True
        print(f"  ✅  {cfg['name']}: "
              f"{len(verts):,} vertices  {len(faces):,} faces")

    if not found_any:
        fig.add_annotation(
            text="No segmentation voxels found",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color="#888888"),
        )

    fig.update_layout(
        paper_bgcolor="#0d0d0d",
        plot_bgcolor="#0d0d0d",
        margin=dict(l=0, r=0, t=45, b=0),
        height=520,
        title=dict(
            text="V3 Fusion — Interactive 3D Segmentation  "
                 "[ drag to rotate · scroll to zoom ]",
            font=dict(color="#cccccc", size=13, family="Courier New"),
            x=0.5,
        ),
        legend=dict(
            font=dict(color="#cccccc", size=12, family="Courier New"),
            bgcolor="rgba(18,18,18,0.85)",
            bordercolor="#333333",
            borderwidth=1,
            x=0.01, y=0.99,
        ),
        scene=dict(
            bgcolor="#0d0d0d",
            xaxis=dict(
                visible=False,
                showbackground=False,
                showgrid=False,
                zeroline=False,
            ),
            yaxis=dict(
                visible=False,
                showbackground=False,
                showgrid=False,
                zeroline=False,
            ),
            zaxis=dict(
                visible=False,
                showbackground=False,
                showgrid=False,
                zeroline=False,
            ),
            camera=dict(
                eye=dict(x=1.6, y=1.6, z=1.0),
                up=dict(x=0, y=0, z=1),
            ),
            aspectmode="data",
        ),
    )

    return fig


# =====================================================================
# 🧠 V3 INFERENCE ENGINE
# =====================================================================
def process_scan(nifti_file):
    if nifti_file is None:
        print("  ⚠️  No file provided")
        return None, None, None, None, None

    print(f"\n{'='*60}")
    print(f"  Processing: {nifti_file.name}")
    print(f"{'='*60}")

    data            = {"image": nifti_file.name}
    data            = val_transforms(data)
    input_tensor    = data["image"].unsqueeze(0).to(device)
    raw_vol_np      = input_tensor.squeeze().cpu().numpy()
    original_affine = data["image_meta_dict"]["affine"].numpy()

    autocast_dtype = (
        torch.bfloat16 if device.type == "cuda" else torch.float32
    )

    with torch.no_grad(), torch.autocast(
        device_type=device.type, dtype=autocast_dtype
    ):

        # ── STAGE 1: RAW FINDER ──────────────────────────────────────
        print("\n  STAGE 1: V1 whole-body scan...")
        out_v1      = sliding_window_inference(
            input_tensor,
            roi_size=(96, 96, 96),
            sw_batch_size=4,
            predictor=model_v1,
            overlap=0.5,
            mode="gaussian",
        )
        raw_mask_v1 = (
            out_v1.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
        )
        print(f"  V1 classes found: {np.unique(raw_mask_v1).tolist()}")

        # ── STAGE 1.5: AIR FILTER + TOP-2 ISOLATION ─────────────────
        print("\n  STAGE 1.5: Air filter + component isolation...")
        clean_mask_v1                    = raw_mask_v1.copy()
        clean_mask_v1[raw_vol_np < 0.05] = 0

        labeled_array, num_features = label((clean_mask_v1 > 0).astype(int))
        component_sizes             = np.bincount(labeled_array.ravel())
        component_sizes[0]          = 0
        top_labels = component_sizes.argsort()[::-1]
        top_labels = [
            lb for lb in top_labels
            if lb != 0 and component_sizes[lb] > 1000
        ][:2]
        print(f"  Kidney candidates: {len(top_labels)}")

        final_pred_v2 = np.zeros_like(clean_mask_v1, dtype=np.uint8)

        if len(top_labels) == 0:
            print("  ⚠️  No valid kidneys found — outputting blank masks")
            v3_ultimate_pred = final_pred_v2

        else:
            # ── STAGE 2: SPECIALIST ──────────────────────────────────
            print(f"\n  STAGE 2: V2 specialist on {len(top_labels)} ROI(s)...")
            for i, lbl_id in enumerate(top_labels):
                single_kidney_mask = (labeled_array == lbl_id)
                coords             = np.argwhere(single_kidney_mask)
                z0, y0, x0         = coords.min(axis=0)
                z1, y1, x1         = coords.max(axis=0)
                P                  = 15
                z0 = max(0, z0 - P)
                y0 = max(0, y0 - P)
                x0 = max(0, x0 - P)
                z1 = min(clean_mask_v1.shape[0], z1 + P + 1)
                y1 = min(clean_mask_v1.shape[1], y1 + P + 1)
                x1 = min(clean_mask_v1.shape[2], x1 + P + 1)

                cropped = input_tensor[:, :, z0:z1, y0:y1, x0:x1]
                print(f"  Kidney {i+1} ROI: {tuple(cropped.shape)}")

                out_v2  = sliding_window_inference(
                    cropped,
                    roi_size=(96, 96, 96),
                    sw_batch_size=4,
                    predictor=model_v2,
                    overlap=0.5,
                    mode="gaussian",
                )
                mask_v2 = (
                    out_v2.argmax(dim=1).squeeze().cpu().numpy().astype(np.uint8)
                )

                local_v1 = single_kidney_mask[z0:z1, y0:y1, x0:x1]
                safe     = binary_dilation(local_v1, iterations=5)
                mask_v2[~safe] = 0

                final_pred_v2[z0:z1, y0:y1, x0:x1] = np.maximum(
                    final_pred_v2[z0:z1, y0:y1, x0:x1], mask_v2
                )
                print(f"  Kidney {i+1} classes: "
                      f"{np.unique(mask_v2).tolist()}")

            # ── STAGE 3: FRANKENSTEIN FUSION ─────────────────────────
            print("\n  STAGE 3: Frankenstein cyst fusion...")
            v3_ultimate_pred          = final_pred_v2.copy()
            v1_cysts                  = (raw_mask_v1 == 3)
            v2_biomass                = (final_pred_v2 > 0)
            cyst_safe                 = binary_dilation(v2_biomass, iterations=3)
            valid_cysts               = v1_cysts & cyst_safe
            v3_ultimate_pred[valid_cysts] = 3
            print(f"  Cyst voxels injected : {valid_cysts.sum():,}")
            print("  ✅ V3 Fusion complete")

    # ── SAVE NIfTI ───────────────────────────────────────────────────
    output_filename = "V3_Ultimate_Prediction.nii.gz"
    nib.save(
        nib.Nifti1Image(v3_ultimate_pred, original_affine),
        output_filename,
    )
    print(f"\n  💾 Saved: {output_filename}")

    # ── 2D SLICE PREVIEWS ────────────────────────────────────────────
    active_z = np.where(
        (v3_ultimate_pred == 2) | (v3_ultimate_pred == 3)
    )[2]
    target_z = (
        active_z[len(active_z) // 2]
        if len(active_z) > 0
        else raw_vol_np.shape[2] // 2
    )
    slice_raw = raw_vol_np[:, :, target_z]

    print(f"\n  🖼️  Generating 2D previews at Z={target_z}...")
    v1_path = generate_plot(
        slice_raw, raw_mask_v1[:, :, target_z],
        f"V1 BASELINE (Hallucinations) | Z={target_z}",
        "v1_preview.png",
    )
    v2_path = generate_plot(
        slice_raw, final_pred_v2[:, :, target_z],
        f"V2 CASCADE (Sterile) | Z={target_z}",
        "v2_preview.png",
    )
    v3_path = generate_plot(
        slice_raw, v3_ultimate_pred[:, :, target_z],
        f"V3 FUSION (Cyst Injection) | Z={target_z}",
        "v3_preview.png",
    )
    print("  ✅ 2D previews done")

    # ── 3D INTERACTIVE FIGURE ────────────────────────────────────────
    print("\n  🧊 Building 3D mesh...")
    fig_3d = build_3d_figure(v3_ultimate_pred)
    print("  ✅ 3D figure ready\n")

    return v1_path, v2_path, v3_path, output_filename, fig_3d


# =====================================================================
# 🌐 FRONTEND
# =====================================================================
CSS = """
body, .gradio-container {
    background: #0a0a0a !important;
    font-family: 'Courier New', monospace !important;
}
.gr-button-primary {
    background: linear-gradient(135deg, #1a1a2e, #16213e) !important;
    border: 1px solid #e94560 !important;
    color: #e94560 !important;
    font-family: 'Courier New', monospace !important;
    letter-spacing: 0.1em !important;
    transition: all 0.3s ease !important;
}
.gr-button-primary:hover {
    background: #e94560 !important;
    color: #ffffff !important;
    box-shadow: 0 0 20px rgba(233,69,96,0.45) !important;
}
footer { display: none !important; }
"""

with gr.Blocks(
    theme=gr.themes.Monochrome(),
    title="Renal AI — V3 Fusion",
) as app:

    # ── Header ──────────────────────────────────────────────────────
    gr.Markdown("""
# 🔬 Renal AI: Production Architecture V3 Fusion
Upload a raw NIfTI CT scan. Three-stage pipeline:
`V1 Hypersensitive Finder` → `V2 Sterile Specialist Cascade` → `V3 Frankenstein Cyst Fusion`
    """)

    # ── Upload + Execute ─────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=3):
            scan_input = gr.File(
                label="📁 Upload Patient CT Scan (.nii.gz)",
                file_types=[".gz", ".nii"],
            )
        with gr.Column(scale=1):
            analyze_btn = gr.Button(
                "⚡ Execute V3 Fusion Pipeline",
                variant="primary",
                size="lg",
            )

    gr.Markdown("---")

    # ── 2D Slice Previews ────────────────────────────────────────────
    gr.Markdown("### 📊 2D Slice Comparison")
    with gr.Row():
        image_v1 = gr.Image(label="🔴 V1 Baseline — Raw Hallucinations")
        image_v2 = gr.Image(label="🟢 V2 Shielded Cascade — Sterile Anatomy")
        image_v3 = gr.Image(label="🔵 V3 Ultimate Fusion — Cyst Injection")

    gr.Markdown("---")

    # ── Interactive 3D Viewer ────────────────────────────────────────
    gr.Markdown("### 🧊 Interactive 3D Segmentation")
    gr.Markdown(
        "🟥 **Kidney** &nbsp;&nbsp; 🟩 **Tumor** &nbsp;&nbsp; 🟦 **Cyst**"
        " &nbsp;|&nbsp; Drag to rotate · Scroll to zoom · Double-click to reset"
    )
    viewer_3d = gr.Plot(label="3D Segmentation Viewer")

    gr.Markdown("---")

    # ── Download ─────────────────────────────────────────────────────
    gr.Markdown("### 💾 Download Full 3D Segmentation")
    file_output = gr.File(
        label="V3_Ultimate_Prediction.nii.gz  (open in ITK-SNAP)"
    )

    # ── Wire everything up ───────────────────────────────────────────
    analyze_btn.click(
        fn=process_scan,
        inputs=scan_input,
        outputs=[image_v1, image_v2, image_v3, file_output, viewer_3d],
    )

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )