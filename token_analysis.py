import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import math

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


model = None
tokenizer = None
current_model_id = None


def load_model(model_id):
    global model, tokenizer, current_model_id

    # Reuse the model if it is already loaded
    if current_model_id == model_id:
        return

    # Release the previous model
    if model is not None:
        model = None
        tokenizer = None
        current_model_id = None

        if device == "cuda":
            torch.cuda.empty_cache()

    # Load the requested model
    print(f"Loading {model_id} on {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model = model.to(device).eval()

    current_model_id = model_id
    print("loaded model")

@torch.inference_mode()
def analyze_token_predictions(text, model_id):

    load_model(model_id)

    tokens = tokenizer.encode(text, add_special_tokens=False)

    # convert token ids to text
    texttokens = tokenizer.convert_ids_to_tokens(tokens)
    readable_tokens = [
        tokenizer.convert_tokens_to_string([token])
        for token in texttokens
    ]

    # Add a special context token so that the model can also assign a probability to the first token
    input_ids = torch.tensor(
        [[tokenizer.eos_token_id] +tokens],
        dtype=torch.long,
        device=device,
    )

    # Get the logits for all tokens 
    logits = model(input_ids, use_cache=False).logits[0, :-1]

    # Convert logits to log probabilities using log softmax
    log_probs = torch.log_softmax(logits.float(), dim=-1)

    # Convert logits to probabilities using softmax
    probs = torch.softmax(logits.float(), dim=-1)

    # Calculate Shannon entropy for each token position in bits
    entropy_bits = -(probs * log_probs).sum(dim=-1) / math.log(2)

    # get top 10 tokens and their logits
    top10_logits, top10_tokens = torch.topk(logits, k=10, dim=-1)

    # convert top 10 predictions for each token to text
    readable_top10_tokens = []
    for pos in top10_tokens:
        top10_texttokens = tokenizer.convert_ids_to_tokens(pos)
        
        readable_top10_tokens.append([
        tokenizer.convert_tokens_to_string([token])
        for token in top10_texttokens
    ])

    # Get probabilities for the top 10 tokens at each position
    top10_probs = torch.gather(probs, dim=-1, index=top10_tokens)

    # Get the logits of the actual tokens
    observed_logits = logits.gather(
        1, input_ids[0, 1:].unsqueeze(1)
    )

    # Calculate the rank of each actual token
    observed_ranks = (logits > observed_logits).sum(dim=-1) + 1

    # Get the probabilities of the actual tokens in the input text
    observed_log_probs = log_probs.gather(
        1, input_ids[0, 1:].unsqueeze(1)
    ).squeeze(1)

    observed_probs = probs.gather(
        1, input_ids[0, 1:].unsqueeze(1)
    ).squeeze(1)

    # change base of log from e to 2 to get surprisal in bits
    surprisal_bits = -observed_log_probs / math.log(2)

    # Calculate excess surprisal in bits
    excess_surprisal_bits = surprisal_bits - entropy_bits

    return {
        "text": text,
        "tokens": tokens,
        "token count": len(tokens),
        "readable_tokens": readable_tokens,
        "probabilities": observed_probs.tolist(),

        "ranks": observed_ranks.tolist(),
        "top 10 probabilities": top10_probs.tolist(),
        "top 10 text": readable_top10_tokens,

        "surprisal": surprisal_bits.tolist(),
        "total surprisal": surprisal_bits.sum().item(),
        "surprisal per token": surprisal_bits.mean().item(),
        "max surprisal": surprisal_bits.max().item(),
        "surprisal std": surprisal_bits.std(unbiased=False).item(),


        "shannon entropy": entropy_bits.tolist(),
        "total shannon entropy": entropy_bits.sum().item(),
        "shannon entropy per token": entropy_bits.mean().item(),
        "max shannon entropy": entropy_bits.max().item(),
        "shannon entropy std": entropy_bits.std(unbiased=False).item(),

        "excess surprisal": excess_surprisal_bits.tolist(),
        "total excess surprisal": excess_surprisal_bits.sum().item(),
        "excess surprisal per token": excess_surprisal_bits.mean().item(),
        "max excess surprisal": excess_surprisal_bits.max().item(),
        "excess surprisal std": excess_surprisal_bits.std(unbiased=False).item(),
    }


if __name__ == "__main__":
    model_id = "Qwen/Qwen3-0.6B-Base"

    text = "The cat sat on the mat."
    r = analyze_token_predictions(text, model_id)
    print(r)
    print(r["text"])
    print(f"tokens: {len(r["tokens"])}")
    print(f"total surprisal: {r["total surprisal"]}")
    print(f"Surprisal per token: {r["surprisal per token"]}")
    print("")

    text = "The cat sat on the LLM."
    r = analyze_token_predictions(text, model_id)
    print(r["text"])
    print(f"tokens: {len(r["tokens"])}")
    print(f"total surprisal: {r["total surprisal"]}")
    print(f"Surprisal per token: {r["surprisal per token"]}")


    print(r["probabilities"])
    print(r["surprisal"])
    print(r["shannon entropy"])
    print(r["tokens"])
    print(r["readable_tokens"])
    print(r["top 10 probabilities"])
    print(r["top 10 text"])
    print(r["surprisal std"])