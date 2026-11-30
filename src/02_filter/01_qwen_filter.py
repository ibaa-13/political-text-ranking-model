"""Sample texts and classify clear US left-right positions with a HF model."""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
INPUT_PATHS = [Path.home() / "paragraphs.parquet", PROJECT_ROOT / "data/processed/paragraphs.parquet"]
OUTPUT_PATH = Path.home() / "ideological_qwen_results.csv"
SEED = 20261119
YES_THRESHOLD = 0.95
SYSTEM_PROMPT = (
    "Classify congressional speech excerpts for a study of US political ideology. "
    "Answer YES only if the excerpt itself clearly endorses or opposes a substantive "
    "policy or political principle that can be placed on a US liberal-conservative "
    "left-right scale. A topic being political, support for a technical or bipartisan "
    "bill, or a speaker's party is not enough. Do not infer unstated positions. "
    "If the direction is unclear, mixed, merely descriptive, procedural, ceremonial, "
    "or not confidently placeable on the left-right scale, answer NO."
)


def score_next_token(model, tokenizer, prompt):
    """Compare continuation likelihoods for YES and NO without padded batches."""
    yes_ids = tokenizer.encode(" YES", add_special_tokens=False)
    no_ids = tokenizer.encode(" NO", add_special_tokens=False)
    if not yes_ids or not no_ids:
        raise ValueError("The tokenizer returned an empty YES or NO label.")
    input_ids = torch.tensor([prompt], device=model.device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        yes_score = no_score = 0.0
        for label_ids, label in ((yes_ids, "YES"), (no_ids, "NO")):
            current_ids, current_mask = input_ids, attention_mask
            total = 0.0
            for token_id in label_ids:
                logits = model(input_ids=current_ids, attention_mask=current_mask).logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise RuntimeError(
                        f"The model returned non-finite logits while scoring {label}. "
                        "This points to a model/precision issue, not a label-tokenization issue."
                    )
                total += float(logits.log_softmax(dim=-1)[token_id].item())
                next_id = torch.tensor([[token_id]], device=current_ids.device)
                current_ids = torch.cat((current_ids, next_id), dim=1)
                current_mask = torch.cat((current_mask, torch.ones_like(next_id)), dim=1)
            if label == "YES":
                yes_score = total
            else:
                no_score = total
    return yes_score, no_score


def load_model(model_name, requested_device):
    device = "cuda" if requested_device == "auto" and torch.cuda.is_available() else requested_device
    if device == "auto":
        device = "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable. Use --device cpu or run on a GPU node.")
    print(f"Loading {model_name} on {torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda":
        from transformers import BitsAndBytesConfig

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to("cpu")
    return tokenizer, model.eval(), device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-14B", help="Hugging Face model ID")
    parser.add_argument("--n-texts", type=int, default=300, help="target total number of texts to classify")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="CSV to resume and extend")
    args = parser.parse_args()
    if args.n_texts < 1:
        parser.error("--n-texts must be positive")

    input_path = next((p for p in INPUT_PATHS if p.exists()), None)
    if input_path is None:
        raise SystemExit("Could not find paragraphs.parquet in ~/ or the project's data/processed folder.")
    data = pd.read_parquet(input_path)
    required = {"para_id", "text"}
    if not required.issubset(data.columns):
        raise ValueError(f"Input is missing required columns: {sorted(required - set(data.columns))}")
    data = data.dropna(subset=["para_id", "text"])
    if data["para_id"].duplicated().any():
        raise ValueError("Input corpus contains duplicate para_id values")

    if args.output.exists():
        saved = pd.read_csv(args.output)
        if not {"para_id", "text", "qwen_label"}.issubset(saved.columns):
            raise ValueError(f"Existing output is missing required columns: {args.output}")
        if saved["para_id"].duplicated().any():
            raise ValueError("Existing Qwen output contains duplicate para_id values")
        unknown_ids = set(saved["para_id"]) - set(data["para_id"])
        if unknown_ids:
            raise ValueError("Existing Qwen output contains para_id values absent from the input corpus")
        current_texts = data.set_index("para_id")["text"]
        for row in saved[["para_id", "text"]].itertuples(index=False):
            if str(current_texts.loc[row.para_id]) != str(row.text):
                raise ValueError(f"Text changed for previously classified para_id {row.para_id}")
        # Keep all prior rows and their labels; only draw new IDs when the target grows.
        existing_ids = set(saved["para_id"])
        remaining = data[~data["para_id"].isin(existing_ids)]
        n_new = max(0, args.n_texts - len(saved))
        if len(remaining) < n_new:
            raise ValueError(f"Need {n_new} additional texts but only {len(remaining)} are available")
        additions = remaining.sample(n=n_new, random_state=SEED).reset_index(drop=True) if n_new else remaining.head(0).copy()
        data = pd.concat([saved, additions], ignore_index=True, sort=False)
        print(f"Resuming with {len(saved)} saved texts; adding {n_new} (target {args.n_texts}).", flush=True)
    else:
        if len(data) < args.n_texts:
            raise ValueError(f"Requested {args.n_texts} texts but only {len(data)} are available")
        data = data.sample(n=args.n_texts, random_state=SEED).reset_index(drop=True)

    pending = data["qwen_label"].isna() if "qwen_label" in data.columns else pd.Series(True, index=data.index)
    if "qwen_label" not in data.columns:
        data["qwen_label"] = ""
    pending |= ~data["qwen_label"].astype(str).str.upper().isin(["YES", "NO"])
    if not pending.any():
        print(f"Target already reached: {len(data)} texts are labeled in {args.output}.", flush=True)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    tokenizer, model, device = load_model(args.model, args.device)

    for i in data.index[pending]:
        text = str(data.at[i, "text"])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Does this excerpt clearly express a position placeable on the US left-right ideological scale? Answer with exactly YES or NO.\n\nExcerpt:\n{text}\n\nLabel:"},
        ]
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            enable_thinking=False,
        )
        token_ids = encoded["input_ids"]
        if torch.is_tensor(token_ids):
            token_ids = token_ids.squeeze(0).tolist()
        elif token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        yes, no = score_next_token(model, tokenizer, list(token_ids))
        if not math.isfinite(yes) or not math.isfinite(no):
            raise RuntimeError(f"Non-finite YES/NO score at excerpt {i}; stopping.")
        a, b = math.exp(yes - max(yes, no)), math.exp(no - max(yes, no))
        p_yes = a / (a + b)
        data.at[i, "qwen_label"] = "YES" if p_yes >= YES_THRESHOLD else "NO"
        data.at[i, "qwen_yes_logprob"] = yes
        data.at[i, "qwen_no_logprob"] = no
        data.at[i, "qwen_yes_confidence"] = p_yes
        data.at[i, "qwen_model"] = args.model
        data.at[i, "qwen_device"] = device
        data.at[i, "qwen_prompt_version"] = "clear-left-right-v2-95pct"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(args.output, index=False)
        completed = int(data["qwen_label"].astype(str).str.upper().isin(["YES", "NO"]).sum())
        print(f"Classified {completed}/{len(data)}", flush=True)

    print(f"Saved {len(data)} rows to {args.output}; {data['qwen_label'].value_counts().to_dict()}", flush=True)


if __name__ == "__main__":
    main()
