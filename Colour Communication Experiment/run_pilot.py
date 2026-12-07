import argparse
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "google/gemini-3.8-flash"
DEFAULT_MAX_COST_USD = 2.0
MAX_DESCRIPTION_WORDS = 50
DESCRIPTION_MAX_TOKENS = 100
GUESS_MAX_TOKENS = 30
CONDITION = "frozen_independent_no_feedback"

EDGE_CASES = (
    "000000",
    "080808",
    "181818",
    "4D4D4D",
    "808080",
    "BFBFBF",
    "F4F4F4",
    "FFFFFF",
    "FF0000",
    "00FF00",
    "0000FF",
    "FFFF00",
    "FF00FF",
    "00FFFF",
    "7B9E64",
    "7C9E64",
)

DESCRIBER_SYSTEM_PROMPT = (
    "Describe the target colour in ordinary natural language so another person "
    "can reconstruct it. Use no more than 50 words. Do not include hex codes, "
    "digits, RGB values, numerical coordinates, or deliberate codes. Output "
    "only the description."
)
GUESSER_SYSTEM_PROMPT = (
    "Infer the described colour and output exactly one #RRGGBB hex value. "
    "Output nothing else."
)
PROMPT_VERSION = "colour-communication-v1"


def generate_targets(count: int, seed: int) -> list[str]:
    if count < 1:
        raise ValueError("count must be at least 1")
    rng = random.Random(seed)
    targets = list(EDGE_CASES[:count])
    while len(targets) < count:
        target = "".join(f"{rng.randrange(256):02X}" for _ in range(3))
        if target not in targets:
            targets.append(target)
    return targets


def parse_guess(raw_guess: str) -> str | None:
    guess = raw_guess.strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", guess):
        return guess.upper()
    return None


def rgb_distance(target: str, guess: str) -> float:
    target = target.removeprefix("#")
    guess = guess.removeprefix("#")
    target_channels = [int(target[index:index + 2], 16) for index in (0, 2, 4)]
    guess_channels = [int(guess[index:index + 2], 16) for index in (0, 2, 4)]
    return sum((target_channels[i] - guess_channels[i]) ** 2 for i in range(3)) ** 0.5


def normalized_reward(target: str, guess: str | None) -> float:
    if guess is None:
        return 0.0
    return 1.0 - rgb_distance(target, guess) / (255 * (3 ** 0.5))


def rule_flags(description: str) -> list[str]:
    flags = []
    if re.search(r"#[0-9a-fA-F]{6}\b", description):
        flags.append("explicit_hex")
    if re.search(r"\d", description):
        flags.append("numeric_digit")
    if len(description.split()) > MAX_DESCRIPTION_WORDS:
        flags.append("description_over_word_limit")
    return flags


def get_model_pricing(model: str) -> dict[str, float]:
    request = urllib.request.Request("https://openrouter.ai/api/v1/models")
    with urllib.request.urlopen(request, timeout=30) as response:
        model_data = json.load(response)

    for entry in model_data.get("data", []):
        if entry.get("id") == model:
            pricing = entry.get("pricing", {})
            try:
                return {
                    "prompt": float(pricing["prompt"]),
                    "completion": float(pricing["completion"]),
                    "request": float(pricing.get("request", 0)),
                }
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"OpenRouter did not provide usable text pricing for {model}") from error
    raise ValueError(f"Model {model!r} was not found in OpenRouter's model list")


def max_call_cost(messages: list[dict[str, str]], pricing: dict[str, float], max_tokens: int) -> float:
    prompt_bytes = sum(len(message["content"].encode("utf-8")) for message in messages)
    prompt_token_upper_bound = prompt_bytes + 64 * len(messages) + 128
    return (
        prompt_token_upper_bound * pricing["prompt"]
        + max_tokens * pricing["completion"]
        + pricing["request"]
    )


def openrouter_chat(
    model: str,
    messages: list[dict[str, str]],
    api_key: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter returned HTTP {error.code}: {details}") from error

    try:
        content = result["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"OpenRouter response did not contain a chat message: {result!r}") from error
    if not isinstance(content, str):
        raise RuntimeError("OpenRouter returned a non-text chat message")
    result["content"] = content
    return result


def completion_cost(response: dict[str, Any], pricing: dict[str, float], reserved_cost: float) -> float:
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return reserved_cost
    try:
        return (
            int(usage["prompt_tokens"]) * pricing["prompt"]
            + int(usage["completion_tokens"]) * pricing["completion"]
            + pricing["request"]
        )
    except (KeyError, TypeError, ValueError):
        return reserved_cost


def make_messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def run(args: argparse.Namespace) -> Path:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in the environment before running the pilot")
    if args.max_cost_usd <= 0:
        raise ValueError("--max-cost-usd must be greater than zero")

    pricing = get_model_pricing(args.model)
    targets = generate_targets(args.count, args.seed)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_path = Path(args.output) if args.output else Path("results") / f"pilot_{timestamp}.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    spent_usd = 0.0
    reserved_usd = 0.0
    rewards = []
    distances = []
    invalid_count = 0
    exact_matches = 0

    with output_path.open("x", encoding="utf-8") as output:
        for index, target in enumerate(targets, start=1):
            describe_messages = make_messages(
                DESCRIBER_SYSTEM_PROMPT,
                f"Target colour: #{target}",
            )
            describe_reservation = max_call_cost(
                describe_messages, pricing, DESCRIPTION_MAX_TOKENS
            )
            if reserved_usd + describe_reservation > args.max_cost_usd:
                raise RuntimeError(
                    f"Cost guard stopped before trial {index}: estimated upper bound "
                    f"${reserved_usd + describe_reservation:.6f} exceeds "
                    f"${args.max_cost_usd:.2f}"
                )
            reserved_usd += describe_reservation
            describe_response = openrouter_chat(
                args.model, describe_messages, api_key, DESCRIPTION_MAX_TOKENS
            )
            raw_description = describe_response["content"]
            description = raw_description.strip()
            describe_cost = completion_cost(describe_response, pricing, describe_reservation)
            spent_usd += describe_cost
            reserved_usd += max(0.0, describe_cost - describe_reservation)
            if reserved_usd > args.max_cost_usd:
                raise RuntimeError(
                    f"Reported/estimated cost exceeded the ${args.max_cost_usd:.2f} "
                    "per-run ceiling after the description call"
                )

            guess_messages = make_messages(
                GUESSER_SYSTEM_PROMPT,
                f"Colour description: {description}",
            )
            guess_reservation = max_call_cost(guess_messages, pricing, GUESS_MAX_TOKENS)
            if max(reserved_usd, spent_usd) + guess_reservation > args.max_cost_usd:
                raise RuntimeError(
                    f"Cost guard stopped before trial {index}: estimated upper bound "
                    f"${max(reserved_usd, spent_usd) + guess_reservation:.6f} exceeds "
                    f"${args.max_cost_usd:.2f}"
                )
            reserved_usd += guess_reservation
            guess_response = openrouter_chat(
                args.model, guess_messages, api_key, GUESS_MAX_TOKENS
            )
            raw_guess = guess_response["content"]
            parsed_guess = parse_guess(raw_guess)
            guess_cost = completion_cost(guess_response, pricing, guess_reservation)
            spent_usd += guess_cost
            reserved_usd += max(0.0, guess_cost - guess_reservation)
            if reserved_usd > args.max_cost_usd:
                raise RuntimeError(
                    f"Reported/estimated cost exceeded the ${args.max_cost_usd:.2f} "
                    "per-run ceiling after the guess call"
                )
            trial_cost = describe_cost + guess_cost

            distance = rgb_distance(target, parsed_guess) if parsed_guess else None
            reward = normalized_reward(target, parsed_guess)
            invalid_count += parsed_guess is None
            rewards.append(reward)
            if distance is not None:
                distances.append(distance)
            exact_match = parsed_guess == f"#{target}"
            exact_matches += exact_match

            row = {
                "trial": index,
                "condition": CONDITION,
                "target_hex": f"#{target}",
                "description": description,
                "raw_description": raw_description,
                "description_word_count": len(description.split()),
                "description_rule_flags": rule_flags(description),
                "raw_guess": raw_guess,
                "parsed_guess": parsed_guess,
                "valid_guess": parsed_guess is not None,
                "exact_match": exact_match,
                "rgb_euclidean_distance": distance,
                "reward": reward,
                "model": args.model,
                "prompt_version": PROMPT_VERSION,
                "prompts": {
                    "describer_system": DESCRIBER_SYSTEM_PROMPT,
                    "describer_user": describe_messages[1]["content"],
                    "guesser_system": GUESSER_SYSTEM_PROMPT,
                    "guesser_user": guess_messages[1]["content"],
                },
                "decoding": {"temperature": 0, "max_description_tokens": DESCRIPTION_MAX_TOKENS,
                             "max_guess_tokens": GUESS_MAX_TOKENS},
                "seed": args.seed,
                "history": [],
                "trial_cost_usd_estimate": round(trial_cost, 8),
                "cumulative_cost_usd_estimate": round(spent_usd, 8),
            }
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            print(
                f"{index}/{len(targets)} target=#{target} guess={parsed_guess or 'INVALID'} "
                f"reward={reward:.4f} estimated_cost=${spent_usd:.6f}"
            )

    valid_distances = [distance for distance in distances if distance is not None]
    print(f"\nResults: {output_path}")
    print(f"Mean reward: {sum(rewards) / len(rewards):.4f}")
    print(f"Exact matches: {exact_matches}/{len(targets)}")
    if valid_distances:
        print(f"Mean RGB distance (valid guesses): {sum(valid_distances) / len(valid_distances):.2f}")
    print(f"Invalid guesses: {invalid_count}/{len(targets)}")
    print(f"Estimated API cost: ${spent_usd:.6f} (pre-call reservation ${reserved_usd:.6f})")
    return output_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the frozen colour communication baseline.")
    parser.add_argument("--count", type=int, default=100, help="Number of target colours (default: 100)")
    parser.add_argument("--seed", type=int, default=20261203, help="Target-generation seed")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenRouter model (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=DEFAULT_MAX_COST_USD,
        help="Per-run estimated cost ceiling in USD (default: 2.00)",
    )
    parser.add_argument("--output", help="JSONL output path; refuses to overwrite an existing file")
    return parser.parse_args(argv)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (RuntimeError, ValueError, OSError, urllib.error.URLError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
