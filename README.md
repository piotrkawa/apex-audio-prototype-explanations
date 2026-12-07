# APEX: Audio Prototype EXplanations for Classification Tasks

APEX is a post-hoc interpretability framework designed for pre-trained audio classification networks. APEX operates directly on the latent features of any arbitrary pre-trained backbone, disentangling the feature space into semantically pure, highly localized time-frequency components. 

Crucially, APEX requires **no fine-tuning of the original backbone** and strictly **preserves the original output predictions (output invariance)**.


![APEX Overview](imgs/teaser.png)

## Installation & Requirements

1. **Python 3.10** is strictly required (due to BirdSet dependencies).
2. Install the core dependencies:
```bash
pip install -r requirements.txt
```

### (Optional) BirdSet Installation
If you plan to run experiments on the BirdSet bioacoustics dataset:
```bash
pip install -e git+https://github.com/DBD-research-group/BirdSet.git#egg=birdset
```
*Note: Due to our feature extraction logic, you must manually apply the patch detailed in `docs/birdset_patch.txt` to the `birdset` transforms module.*

---

## 1. Datasets Preparation

**Deepfake Audio (WaveFake)**: Download the WaveFake dataset (which includes the LJSpeech corpus and generated counterparts) into the `./data/wavefake/` directory.

**Bioacoustics (BirdSet)**: Download the BirdSet datasets into the `./data/birdset/` directory.

---

## 2. Training APEX (Disentanglement Module)

To make a pre-trained base model interpretable, you do not need to retrain the backbone. You simply train the APEX disentanglement matrix ($U$) via `main_audio.py`.

```bash
python main_audio.py \
    --config_path configs/hifiGAN_square.yaml \
    --weights_path /path/to/your/pretrained_convnext.pth \
    --model_name convnext-base-224-22k \
    --matrix_type invertible \
    --output_path trained_models/hifiGAN_square_apex \
    --num_epochs 20 \
    --n_steps 10 \
    --N_start 100 \
    --N_end 5
```

This will extract standard prototypes, train the invertible matrix $U$ to maximize spatial/temporal purity (based on the `purity_type` specified in your config), and save the matrix to the `--output_path`.

---

## 3. Evaluation & Masking Ablation

The evaluation script (`evaluate.py`) computes standard classification metrics (cmAP, AUROC, Equal Error Rate). To prove that the regions identified by APEX are highly essential to the model's decision-making process, we perform a masking ablation study.

**APEX-Guided Masking (Removes the highlighted prototype region):**
```bash
python evaluate.py \
    --config_path configs/hifiGAN_square.yaml \
    --output_path trained_models/hifiGAN_square_apex \
    --model_path /path/to/your/pretrained_convnext.pth \
    --model_name convnext-base-224-22k \
    --dataset_name hifiGAN
```

**Random Masking Baseline:**
Append the `--random` flag to evaluate the model's accuracy when masking random regions instead of the APEX-identified regions.
```bash
python evaluate.py \
    --config_path configs/hifiGAN_square.yaml \
    --output_path trained_models/hifiGAN_square_apex \
    --model_path /path/to/your/pretrained_convnext.pth \
    --model_name convnext-base-224-22k \
    --dataset_name hifiGAN \
    --random \
    --seed 1
```

---

## 4. Visual Explanations

### Generate APEX Explanations
To generate and save the visual time-frequency prototype heatmaps on top of the original spectrograms (as seen in Figure 4 and 6 of the paper):
```bash
python explain_audio.py \
    --config_path configs/hifiGAN_square.yaml \
    --output_path trained_models/hifiGAN_square_apex \
    --model_path /path/to/your/pretrained_convnext.pth \
    --model_name convnext-base-224-22k \
    --matrix_type invertible \
    --save_heatmap
```

### Baselines: Grad-CAM & LIME
We provide baseline attribution scripts for comparative evaluation against standard vision-based techniques.

**Grad-CAM:**
```bash
python gradcam_audio.py \
    --config_path configs/hifiGAN_square.yaml \
    --output_path outputs/gradcam \
    --model_name convnext-base-224-22k \
    --model_path /path/to/your/pretrained_convnext.pth \
    --num_samples 10
```

**LIME:**
```bash
python visualize_lime.py \
    --config_path configs/hifiGAN_square.yaml \
    --output_path outputs/lime \
    --model_name convnext-base-224-22k \
    --model_path /path/to/your/pretrained_convnext.pth \
    --repeat 10
```

---

## Acknowledgments

Our implementation builds on [EPIC](https://github.com/piotr310100/EPIC/tree/main) and [AudioProtoPNet](https://github.com/DBD-research-group/AudioProtoPNet). We trained the base models using AudioProtoPNet and use the feature extractor from its [AudioProtoPNet-5-BirdSet-XCL checkpoint on Hugging Face](https://huggingface.co/DBD-research-group/AudioProtoPNet-5-BirdSet-XCL).

---

## Citation

If you use APEX in your research, please cite our paper:

```bibtex
@article{kawa2026apex,
  title={APEX: Audio Prototype EXplanations for Classification Tasks},
  author={Kawa, Piotr and Howil, Kornel and Borycki, Piotr and Adamczyk, Mi{\l}osz and Spurek, Przemys{\l}aw and Syga, Piotr},
  journal={arXiv preprint arXiv:2605.10153},
  year={2026}
}
```
