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
        ).squeeze(1)

    return [
        (tokenizer.decode([token]), probability.item())
        for token, probability in zip(tokens, actual_probs)
    ]


text = "The cat sat on the car."
print(token_probabilities(text))
text = "The cat sat on the mat."
print(token_probabilities(text))
text = "The cat sat on the underworld."
print(token_probabilities(text))