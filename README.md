# UniSTF
This is the official code repository for our paper **"[A Spatiotemporal Foundation Model for Cross-Domain Variable-Channel Traffic Activity Prediction]"** (Under Review). 
**UniSTF** aims to explore the potential of utilizing a unified model for generalization across spatiotemporal series application domains. We provide this implementation to facilitate research in cross-domain spatiotemporal sequence learning and variable-channel traffic activity forecasting.

## Project Structure
```text
UniST-main/
│
├── dataset/                   # Directory for datasets
│   ├── BJ15_30min_QHm.npy     # Example dataset file (organized by city/resolution, containing different types of traffic activity)
│   └── README.md              # Detailed description of the dataset structure
│
├── models/                    # Core codebase for model architecture and training
│   ├── main.py                # Main execution script for training/turning/testing
│   ├── model.py               # Main UniSTF architecture
│   ├── DataFactory.py         # Data loading and preprocessing pipeline
│   ├── EXembed.py             # External/temporal feature embedding (POI, Time)
│   ├── InstructionGen.py      # Hierarchical domain instruction adaptive generator
│   ├── InterAttention.py      # Inter-channel spatiotemporal attention module
│   ├── STprompt.py            #  prompt network
│   ├── STmasking.py           # Spatiotemporal masking strategy for pre-training/turning
│   ├── revin_norm_.py         # Reversible Instance Normalization (RevIN) module
│   └── PosEmbed.py            # Positional embedding module
│
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore rules
└── README.md                  # Project documentation
```

## Getting Started

### Requirements
Our experimental environments include Python 3.8, Pytorch 1.11.0 with CUDA 11.3, and transformers 4.31.0. To install all dependencies, please refer to requirements.txt.


### Dataset Preparation
Please download the required datasets and place them in the dataset/ folder.
Note: The data is stored in .npy format, organized by city and spatiotemporal resolution. For detailed data structures and key definitions (e.g., time_seq, gd_poi, domain_type), please refer to dataset/README.md.

### Running the Code
We provide different parameter settings in models/main.py to configure experiments. The unified model supports cross-domain pre-training, (few-shot) fine-tuning, and zero-shot evaluation.
