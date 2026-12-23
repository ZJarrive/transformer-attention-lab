"""A compact encoder for a synthetic token-detection exercise."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Encoder(nn.Module):
    def __init__(self, d_model=32, heads=4, length=9):
        super().__init__()
        self.embedding = nn.Embedding(10, d_model)
        position = torch.arange(length).unsqueeze(1)
        scale = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000) / d_model))
        encoding = torch.zeros(length, d_model)
        encoding[:, 0::2] = torch.sin(position * scale)
        # Odd widths have one more sine column than cosine columns.
        encoding[:, 1::2] = torch.cos(position * scale[: d_model // 2])
        self.register_buffer("position", encoding)
        self.attention = nn.MultiheadAttention(d_model, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, 2)

    def forward(self, tokens, return_attention=False):
        x = self.embedding(tokens) * math.sqrt(self.embedding.embedding_dim)
        x = x + self.position[: tokens.size(1)]
        attended, weights = self.attention(
            x, x, x, need_weights=return_attention, average_attn_weights=False
        )
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ffn(x))
        logits = self.classifier(x[:, 0])
        return (logits, weights) if return_attention else logits


def dataset(count, seed):
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 2
    tokens = torch.randint(1, 9, (count, 9), generator=generator)
    tokens[:, 0] = 0
    positions = torch.randint(1, 9, (count,), generator=generator)
    rows = torch.nonzero(labels, as_tuple=True)[0]
    tokens[rows, positions[rows]] = 9
    index = torch.randperm(count, generator=generator)
    return TensorDataset(tokens[index], labels[index])


@torch.no_grad()
def evaluate(model, data):
    model.eval()
    logits = model(data.tensors[0])
    return (logits.argmax(1) == data.tensors[1]).float().mean().item()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = Encoder()
    train, test = dataset(1200, 1), dataset(240, 2)
    loader = DataLoader(
        train, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(42)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    criterion = nn.CrossEntropyLoss()
    losses = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for tokens, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(tokens), labels)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(tokens)
        losses.append(round(total / len(train), 6))
        print(f"Epoch {epoch + 1}: loss={losses[-1]:.4f}", flush=True)
    accuracy = evaluate(model, test)
    examples = []
    with torch.no_grad():
        for tokens, target in zip(*test[:10]):
            logits, weights = model(tokens.unsqueeze(0), return_attention=True)
            examples.append(
                {
                    "tokens": tokens.tolist(),
                    "target": int(target),
                    "prediction": int(logits.argmax(1)),
                    "probabilities": logits.softmax(1)[0].tolist(),
                    "attention": weights[0].tolist(),
                }
            )
    results = {
        "model": "Transformer encoder",
        "dataset": "synthetic token detection",
        "seed": 42,
        "train_samples": len(train),
        "test_samples": len(test),
        "parameters": sum(p.numel() for p in model.parameters()),
        "loss": losses,
        "accuracy": accuracy,
        "examples": examples,
    }
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    main()
