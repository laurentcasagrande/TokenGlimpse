# Text analyser

All app code (Python, HTML, CSS and JavaScript) is in `visualiseSurprisal.py`.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run visualiseSurprisal.py
```

Click **Analyse** to colour the returned tokens from green (low) to red (high).
Click a token to see its value. Editing the text immediately clears the colours.

Replace `toData(text)` with your implementation returning `texts, values`.
For now it returns the fixed sample sentence and values.
