import argparse
import torch

from model import GPT, GPTConfig
from tokenizer import CharTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", default="checkpoints/film_gpt.pt")
parser.add_argument("--tokens", type=int, default=500)
parser.add_argument("--temperature", type=float, default=0.8)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# load the trained model
ckpt = torch.load(args.ckpt, map_location=device)
tok = CharTokenizer(ckpt["chars"])
model = GPT(GPTConfig(**ckpt["config"])).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

# chat loop
while True:
    title = input("\nMovie title (press Enter to quit): ").strip()
    if not title:
        break

    prompt = f"TITLE: {title}\nPLOT:"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=args.tokens, temperature=args.temperature)
    text = tok.decode(out[0].tolist())

    print(text.split("\n\n")[0])