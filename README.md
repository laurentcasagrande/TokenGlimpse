# TokenGlimpse

Explore language model predictions token by token in an interactive
Streamlit app. View token probabilities, surprisal, Shannon entropy, excess surprisal
and the ten most likely alternative tokens.

This repository accompanies a future blog post on [casagrande.de](https://casagrande.de).

Enter text, choose a model, and click **Analyse**.
Click any token to inspect its details.

Models are downloaded from Hugging Face on first use and run locally
using your CPU or a CUDA-compatible GPU.

![TokenGlimpse showing token surprisal](thumbmail.png "example for token surprisal")

## Installation

### 1. Create a virtual environment

```sh
python -m venv .venv
```

Activate the environment:

**Windows:**

```sh
.venv\Scripts\activate
```

**Linux / macOS:**

```sh
source .venv/bin/activate
```

### 2. Install PyTorch

Install PyTorch by following the instructions on the
[official PyTorch website](https://pytorch.org/get-started/locally/).

Select CUDA if you have a compatible NVIDIA GPU and want
to enable GPU acceleration. Otherwise, select CPU.

The app automatically detects CUDA availability and falls
back to the CPU if CUDA is unavailable.

### 3. Install the remaining dependencies

```sh
python -m pip install -r requirements.txt
```

### 4. Run the app

```sh
python -m streamlit run app.py
```