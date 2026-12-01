"""
Train the Transformer on small sequence-to-sequence tasks and measure exact-match accuracy
on fresh, unseen examples.

    python train.py                 # all three tasks
    python train.py --task add      # one task

Tasks (digits are tokens, so the model has to learn the algorithm, not arithmetic tables):
    reverse  3 9 1 4      -> 4 1 9 3
    sort     3 9 1 4      -> 1 3 4 9
    add      4 7 2 + 9 5  -> 5 6 7          (472 + 95 = 567)
"""

import argparse
import random
import time

import torch

from transformer import Transformer, label_smoothed_loss, noam_rate

# vocabulary: three special tokens, the ten digits, and "+"
PAD, BOS, EOS = 0, 1, 2
DIGIT_OFFSET = 3
PLUS = 13
VOCAB_SIZE = 14


def digits_to_tokens(digits):
    return [DIGIT_OFFSET + digit for digit in digits]


def random_digits(rng, low, high):
    return [rng.randrange(10) for _ in range(rng.randint(low, high))]


def make_example(task, rng):
    """One (source tokens, target tokens) pair for the task."""
    if task == "reverse":
        digits = random_digits(rng, 3, 12)
        return digits_to_tokens(digits), digits_to_tokens(digits[::-1])
    if task == "sort":
        digits = random_digits(rng, 3, 12)
        return digits_to_tokens(digits), digits_to_tokens(sorted(digits))
    if task == "add":
        left = rng.randrange(10 ** rng.randint(1, 5))
        right = rng.randrange(10 ** rng.randint(1, 5))
        source = digits_to_tokens([int(c) for c in str(left)]) + [PLUS] + digits_to_tokens([int(c) for c in str(right)])
        return source, digits_to_tokens([int(c) for c in str(left + right)])
    raise ValueError(f"unknown task {task}")


def pad_to(sequences, length):
    return [sequence + [PAD] * (length - len(sequence)) for sequence in sequences]


def make_batch(task, rng, size):
    """
    source:        the input, padded
    decoder_input: BOS + target   (what the decoder sees, shifted right)
    decoder_label: target + EOS   (what it must predict at each position)
    """
    examples = [make_example(task, rng) for _ in range(size)]
    sources = [source for source, _ in examples]
    targets = [target for _, target in examples]
    decoder_inputs = [[BOS] + target for target in targets]
    decoder_labels = [target + [EOS] for target in targets]

    source_len = max(len(source) for source in sources)
    target_len = max(len(label) for label in decoder_labels)
    return (
        torch.tensor(pad_to(sources, source_len)),
        torch.tensor(pad_to(decoder_inputs, target_len)),
        torch.tensor(pad_to(decoder_labels, target_len)),
    )


def build_model():
    # a small configuration of the paper's base model (6 layers, d_model 512) so it trains on a CPU in minutes
    return Transformer(VOCAB_SIZE, PAD, layers=2, d_model=128, heads=4, d_ff=512, dropout=0.1, max_len=64)


def train(task, steps, batch_size, warmup, seed):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = build_model()
    # 5.3: Adam with beta2 = 0.98 and eps = 1e-9; the schedule sets the learning rate each step
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: noam_rate(step + 1, model.d_model, warmup))

    model.train()
    for step in range(1, steps + 1):
        source, decoder_input, decoder_label = make_batch(task, rng, batch_size)
        loss = label_smoothed_loss(model(source, decoder_input), decoder_label, PAD)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 500 == 0:
            print(f"  {task:<8} step {step:>5}  loss {loss.item():.3f}")
    return model


def evaluate(model, task, examples, seed):
    """Exact match: the whole output sequence must equal the target, EOS included."""
    model.eval()
    rng = random.Random(seed)  # a different seed from training, so these are fresh examples
    source, _, decoder_label = make_batch(task, rng, examples)
    predicted = model.greedy_decode(source, BOS, EOS, max_len=decoder_label.size(1))
    return exact_match(predicted, decoder_label)


def exact_match(predicted, labels):
    """Share of rows where the prediction, padded to the label width, equals the label."""
    padded = torch.full_like(labels, PAD)
    width = min(predicted.size(1), labels.size(1))
    padded[:, :width] = predicted[:, :width]
    return (padded == labels).all(dim=1).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["reverse", "sort", "add", "all"], default="all")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tasks = ["reverse", "sort", "add"] if args.task == "all" else [args.task]
    results = []
    for task in tasks:
        start = time.perf_counter()
        model = train(task, args.steps, args.batch_size, args.warmup, args.seed)
        accuracy = evaluate(model, task, examples=2000, seed=args.seed + 1000)
        results.append((task, accuracy, time.perf_counter() - start))

    parameters = sum(parameter.numel() for parameter in build_model().parameters())
    print(f"\n{parameters:,} parameters, {args.steps} steps x batch {args.batch_size}")
    print(f"{'task':<10}{'exact match (2000 unseen)':>28}{'train time':>14}")
    for task, accuracy, seconds in results:
        print(f"{task:<10}{accuracy:>27.1%}{seconds:>12.0f} s")


if __name__ == "__main__":
    main()
