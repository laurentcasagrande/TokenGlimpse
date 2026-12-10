import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "Qwen/Qwen3-0.6B-Base"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model = model.to(device).eval()


def token_probabilities(text):
    tokens = tokenizer.encode(text, add_special_tokens=False)

    # Add a start-of-text context token so that the model can also assign a probability to the first token
    input_ids = torch.tensor(
        [[tokenizer.eos_token_id] + tokens], device=device
    )

    with torch.no_grad():
        # Get the logits for all tokens except the last one
        logits = model(input_ids).logits[0, :-1]

        # Convert logits to probabilities using softmax
        probs = torch.softmax(logits, dim=-1)

        # Get the probabilities of the actual tokens in the input text
        actual_probs = probs.gather(
            1, input_ids[0, 1:].unsqueeze(1)
        )

    return actual_probs

def text_entropy(text):
    actual_probs = token_probabilities(text)

    H = -(actual_probs * actual_probs.log2()).sum()

    return H

def text_surprisal(text):
    actual_probs = token_probabilities(text)

    S = -actual_probs.log2().sum()    

    return S