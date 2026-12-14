"""Estimate tokens and cost of a prompt without any dependency."""
import re, sys, json, argparse

# USD per 1M tokens (input, output). Edit this dict, or pass --prices FILE.
PRICES = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-sonnet": (3.00, 15.00),
    "claude-haiku": (0.80, 4.00),
    "gemini-flash": (0.10, 0.40),
}
_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def estimate_tokens(text: str) -> int:
    """Heuristic: max of chars/4 and ~1.3 tokens per word-piece. Within ~15% for English."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return 0
    by_chars = len(text) / 4
    by_words = len(_WORD.findall(text)) * 1.15
    # non-latin scripts (e.g. Arabic) tokenize denser: count them closer to 1 token per 2 chars
    nonlatin = sum(1 for c in text if ord(c) > 0x024F)
    adj = nonlatin / 2 - nonlatin / 4
    return int(round(max(by_chars, by_words) + adj))

def cost(tokens_in: int, tokens_out: int = 0, model: str = "gpt-4o", prices=None) -> float:
    """Cost in USD. `prices` is a {model: (input, output)} table, PRICES by default."""
    table = PRICES if prices is None else prices
    if model not in table:
        raise ValueError(f"unknown model {model!r}; known: {', '.join(sorted(table))}")
    pin, pout = table[model]
    return (tokens_in * pin + tokens_out * pout) / 1_000_000

def load_prices(path):
    """Read a JSON file of {model: [input, output]} prices, added to or overriding PRICES."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        raise ValueError(f"no such file: {path}")
    except IsADirectoryError:
        raise ValueError(f"is a directory: {path}")
    except PermissionError:
        raise ValueError(f"permission denied: {path}")
    except OSError as exc:
        raise ValueError(f"could not read {path}: {exc.strerror or exc}")
    try:
        parsed = json.loads(data.decode("utf-8-sig"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8 (byte {exc.start}); convert it to UTF-8 first")
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}")
    if not isinstance(parsed, dict) or not parsed:
        raise ValueError(f"{path} must be a JSON object of model: [input, output] prices")
    table = dict(PRICES)
    for name, pair in parsed.items():
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"{path}: {name} must be [input, output], two numbers")
        for v in pair:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{path}: {name} must be [input, output], two numbers")
            if v < 0:
                raise ValueError(f"{path}: {name} prices cannot be negative")
        table[str(name)] = (float(pair[0]), float(pair[1]))
    return table

def _decode(data, source):
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source} is not valid UTF-8 (byte {exc.start}); convert it to UTF-8 first")

def read_input(path):
    """Read the input as text, or raise ValueError with a message safe to print."""
    if path is None:
        stream = getattr(sys.stdin, "buffer", None)
        if stream is None:          # already a text stream (tests, some runners)
            return sys.stdin.read()
        return _decode(stream.read(), "stdin")
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        raise ValueError(f"no such file: {path}")
    except IsADirectoryError:
        raise ValueError(f"is a directory: {path}")
    except PermissionError:
        raise ValueError(f"permission denied: {path}")
    except OSError as exc:
        raise ValueError(f"could not read {path}: {exc.strerror or exc}")
    return _decode(data, path)

def main(argv=None):
    p = argparse.ArgumentParser(prog="tokenwise", description="Estimate tokens and cost.")
    p.add_argument("file", nargs="?", help="file to read (default: stdin)")
    p.add_argument("--out", type=int, default=0, help="expected output tokens")
    p.add_argument("--prices", metavar="FILE", help="JSON file of {model: [input, output]} prices to add or override")
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    prices = PRICES
    if a.prices:
        try:
            prices = load_prices(a.prices)
        except ValueError as exc:
            print(f"tokenwise: {exc}", file=sys.stderr)
            return 2
    try:
        text = read_input(a.file)
    except ValueError as exc:
        print(f"tokenwise: {exc}", file=sys.stderr)
        return 2
    n = estimate_tokens(text)
    rows = {m: round(cost(n, a.out, m, prices), 6) for m in prices}
    try:
        if a.json:
            print(json.dumps({"tokens": n, "cost_usd": rows}, indent=2))
        else:
            print(f"~{n} tokens ({len(text)} chars)")
            for m, c in sorted(rows.items(), key=lambda x: (x[1], x[0])):
                print(f"  {m:<14} ${c:.6f}")
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except BrokenPipeError:
            pass
        return 0
    return 0

if __name__ == "__main__":
    sys.exit(main())
