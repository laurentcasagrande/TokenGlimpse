import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import math

model_id = "Qwen/Qwen3-0.6B-Base"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)
model = model.to(device).eval()

@torch.inference_mode()
def text_surprisal(text):
    tokens = tokenizer.encode(text, add_special_tokens=False)

    # Add a start-of-text context token so that the model can also assign a probability to the first token
    input_ids = torch.tensor(
        [[tokenizer.eos_token_id] + tokens],
        dtype=torch.long,
        device=device,
    )

    # Get the logits for all tokens except the last one
    logits = model(input_ids, use_cache=False).logits[0, :-1]

    # Convert logits to log probabilities using softmax
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    # Get the probabilities of the actual tokens in the input text
    observed_log_probs = log_probs.gather(
        1, input_ids[0, 1:].unsqueeze(1)
    ).squeeze(1)

    # change base of log from e to 2 to get surprisal in bits
    surprisal_bits = -observed_log_probs / math.log(2)

    return {
        "text": text,
        "tokens": len(tokens),
        "total_surprisal": surprisal_bits.sum().item(),
        "surprisal_per_token": surprisal_bits.mean().item(),
    }


if __name__ == "__main__":
    text = "The cat sat on the car."
    r = text_surprisal(text)
    print(r["text"])
    print(f"tokens: {r["tokens"]}")
    print(f"total surprisal: {r["total_surprisal"]}")
    print(f"Surprisal per token: {r["surprisal_per_token"]}")
    print("")

    text = "The cat sat on the mat."
    r = text_surprisal(text)
    print(r["text"])
    print(f"tokens: {r["tokens"]}")
    print(f"total surprisal: {r["total_surprisal"]}")
    print(f"Surprisal per token: {r["surprisal_per_token"]}")
    print("")

    text = "The cat sat on the underworld."
    r = text_surprisal(text)
    print(r["text"])
    print(f"tokens: {r["tokens"]}")
    print(f"total surprisal: {r["total_surprisal"]}")
    print(f"Surprisal per token: {r["surprisal_per_token"]}")
    print("")