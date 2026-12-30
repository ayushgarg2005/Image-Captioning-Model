# Image Captioning with Attention

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayushgarg2005/Image-Captioning-Model/blob/main/ImageCaptioningModelAttention.ipynb)

An attention-based image captioning model implemented in PyTorch. The notebook uses a pretrained ResNet-18 convolutional encoder and an LSTM decoder with Bahdanau attention to generate captions for images from the Flickr8k dataset.

## Features

- Pretrained **ResNet-18** encoder that retains the 7 x 7 spatial feature grid
- **Bahdanau attention** over 49 image regions while each word is generated
- **LSTM decoder** for sequence prediction
- Training with teacher forcing and cross-entropy loss
- Attention-map visualization for generated captions
- Vocabulary filtering, padding, and unknown-word handling

## Model Overview

```text
Image
  -> ResNet-18 (feature extraction)
  -> 49 spatial features, 512 channels each
  -> Bahdanau attention
  -> LSTM decoder
  -> Caption tokens
```

The decoder initializes its hidden state from the mean image feature. At every decoding step, it combines the previous LSTM state with the spatial image features to calculate attention weights, builds a context vector, and predicts the next word.

## Dataset

The notebook downloads and uses the [Flickr8k dataset](https://github.com/jbrownlee/Datasets/tree/master/Flickr8k_Dataset):

- 8,091 images
- 5 captions per image
- 6,000 training images
- Flickr8k test-image list
- Vocabulary words included when they occur at least 5 times in the training captions

The notebook downloads `Flickr8k_Dataset.zip` and `Flickr8k_text.zip`, extracts them into `flickr8k/`, and uses the provided train and test image lists.

## Getting Started

### Run in Google Colab

Open the notebook in Colab with the badge above. The notebook downloads and prepares the dataset automatically.

### Run locally

```bash
git clone https://github.com/ayushgarg2005/Image-Captioning-Model.git
cd Image-Captioning-Model
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision pillow matplotlib jupyter
jupyter notebook
```

Open `ImageCaptioningModelAttention.ipynb` and run the cells in order. A CUDA-enabled GPU is recommended, although the notebook automatically falls back to CPU.

## Notebook Workflow

1. Download and extract Flickr8k.
2. Load image names and matching captions.
3. Clean captions and add `<start>` and `<end>` tokens.
4. Build a vocabulary and encode words as IDs.
5. Pad caption sequences to the longest training caption.
6. Create a PyTorch `Dataset` and `DataLoader`.
7. Extract 49 spatial features with ResNet-18.
8. Train the Bahdanau attention decoder for 15 epochs.
9. Save `attention_decoder.pth`.
10. Generate a caption and visualize the attention map for each generated word.

## Training

The default notebook configuration uses:

| Setting | Value |
| --- | --- |
| Batch size | 32 |
| Epochs | 15 |
| Embedding size | 256 |
| LSTM hidden size | 512 |
| Attention hidden size | 256 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Cross-entropy, ignoring padding |

The encoder uses pretrained ResNet-18 weights and is kept frozen during training. Only the decoder and attention parameters are optimized.

After training, the decoder weights are saved to:

```text
attention_decoder.pth
```

## Project Structure

```text
.
├── ImageCaptioningModelAttention.ipynb
└── README.md
```

## Notes

- Running the full dataset preparation and 15 training epochs may take a while on CPU.
- The notebook stores downloaded datasets and generated model weights in its working directory.
- Generated attention maps are visualized as 7 x 7 heatmaps over the resized 224 x 224 image.
