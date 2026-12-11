# TokenGlimpse

Explore language model predictions token by token in an interactive Streamlit app. View probabilities, surprisal, Shannon entropy, and the ten most likely alternative tokens.

This repository was written for a blog post on [casagrande.de](https://casagrande.de).

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Enter text, choose a model, and click **Analyse**. Click a token to inspect its details.

Models download from Hugging Face on first use and run locally on your CPU or CUDA GPU.

![TokenGlimpse showing token surprisal](thumbmail.png)

### GPU Acceleration (Optional)

If you have a compatible NVIDIA GPU and want to run the model using GPU acceleration, you need to install the CUDA-enabled version of PyTorch.

Follow the installation instructions on the [official PyTorch website](https://pytorch.org/get-started/locally/) and select the CUDA version compatible with your system.

If CUDA is unavailable, the model will automatically fall back to using the CPU.