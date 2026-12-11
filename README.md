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