"""Exercise cold/warm prefix reuse on a running multi-slot dense server.

Run with a local SM70 Q4_K INT8 server, four slots, --no-drafter and
--unlock-concurrency. Only synthetic prompts are sent. No model is downloaded.
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="local")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=2)
    args = parser.parse_args()
    if args.tokens < 1 or args.repeat < 1:
        parser.error("tokens and repeat must be positive")

    # Mix nearly identical prompts with short and long uncached tails.
    prefix = "Answer the following science question in clear, complete sentences. "
    prompts = [prefix + question for question in (
        "Why is the sky blue?",
        "Why is the sky red at sunset?",
        "Why is the sky dark at night?",
        "How do bees navigate?",
        "Explain the difference between reflection and refraction using an example.",
        "Explain the difference between reflection and refraction using an example. Include a diagram in words.",
        "Explain the difference between a lunar eclipse and a solar eclipse.",
        "Describe how the seasons vary between the two hemispheres as Earth moves around the Sun.",
    )]

    def ask(prompt):
        body = dict(model=args.model, temperature=0, max_tokens=args.tokens,
                    messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(args.url.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as response:
            result = json.load(response)
        choice = result["choices"][0]
        msg = choice["message"]
        count = result["usage"]["completion_tokens"]
        if not count or not (msg.get("content") or msg.get("reasoning_content")):
            raise RuntimeError("Empty completion")
        return msg.get("reasoning_content"), msg.get("content"), count, choice["finish_reason"]

    expected = [ask(p) for p in prompts]
    failures = 0
    for trial in range(args.repeat):
        order = list(range(len(prompts)))
        if trial % 2:
            order.reverse()
        for workers in (4, 2, 1):
            with ThreadPoolExecutor(workers) as pool:
                answers = pool.map(ask, [prompts[i] for i in order])
                mismatches = [i for i, answer in zip(order, answers) if answer != expected[i]]
            print(f"trial={trial} concurrency={workers} mismatched prompts={mismatches}", flush=True)
            failures += len(mismatches)
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
