from tokenwise import estimate_tokens, cost
def test_empty(): assert estimate_tokens("") == 0
def test_english():
    n = estimate_tokens("The quick brown car jumps over the lazy bridge.")
    assert 8 <= n <= 14
def test_arabic_denser():
    assert estimate_tokens("بسم الله الرحمن الرحيم") > len("بسم الله الرحمن الرحيم") / 4
def test_cost(): assert abs(cost(1_000_000, 0, "gpt-4o") - 2.5) < 1e-9

# regression tests: review findings
def test_unknown_model_friendly():
    import pytest
    with pytest.raises(ValueError, match="unknown model"):
        cost(10, 0, "no-such-model")
def test_cli_missing_file(capsys):
    from tokenwise import main
    assert main(["/no/such/file.txt"]) == 2

# --- adversarial / string-edge regression tests (0.2.0) ---
import json
import pytest
from tokenwise import main

@pytest.mark.parametrize("text", ["", " ", "\n\n", "\x00\x01", "a" * 100000, "\U0001F600" * 100,
                                  "بِسْمِ اللَّهِ" * 50, "\u202e", "\t\r\n"])
def test_hostile_input_never_raises(text):
    n = estimate_tokens(text)
    assert isinstance(n, int) and n >= 0

def test_non_string_rejected():
    with pytest.raises(TypeError):
        estimate_tokens(None)

def test_estimate_is_monotonic():
    assert estimate_tokens("a b c") <= estimate_tokens("a b c d e f g h")

def test_cost_edges():
    assert cost(0, 0, "gpt-4o") == 0.0
    assert cost(1, 1, "gpt-4o") > 0
    with pytest.raises(ValueError):
        cost(1, 0, "")

def test_main_missing_file_is_clean(tmp_path, capsys):
    rc = main([str(tmp_path / "nope.txt")])
    err = capsys.readouterr().err
    assert rc == 2 and "no such file" in err and "Traceback" not in err

def test_main_directory_is_clean(tmp_path, capsys):
    rc = main([str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 2 and "is a directory" in err and "Traceback" not in err

def test_main_invalid_utf8_is_clean(tmp_path, capsys):
    p = tmp_path / "latin1.txt"
    p.write_bytes(b"Caf\xe9 and more text here")
    rc = main([str(p)])
    err = capsys.readouterr().err
    assert rc == 2 and "UTF-8" in err and "Traceback" not in err

def test_main_bom_file(tmp_path, capsys):
    p = tmp_path / "bom.txt"
    p.write_bytes(b"\xef\xbb\xbfhello world")
    assert main([str(p)]) == 0
    assert "hello world" not in capsys.readouterr().out  # counts chars, prints no text

def test_bom_does_not_change_count(tmp_path, capsys):
    plain = tmp_path / "plain.txt"; plain.write_text("hello world", encoding="utf-8")
    bom = tmp_path / "bom.txt"; bom.write_bytes(b"\xef\xbb\xbfhello world")
    main([str(plain), "--json"]); a = json.loads(capsys.readouterr().out)
    main([str(bom), "--json"]); b = json.loads(capsys.readouterr().out)
    assert a == b

class _FakeStdin:
    def __init__(self, data): self.buffer = __import__("io").BytesIO(data)

def test_main_stdin_bytes(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", _FakeStdin("hello there".encode("utf-8")))
    assert main([]) == 0
    assert "tokens" in capsys.readouterr().out

def test_main_stdin_text_stream(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO("hello there"))
    assert main([]) == 0
    assert "tokens" in capsys.readouterr().out

def test_main_stdin_invalid_utf8(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", _FakeStdin(b"\xff\xfe bad"))
    assert main([]) == 2
    assert "UTF-8" in capsys.readouterr().err

def test_main_json_shape(tmp_path, capsys):
    p = tmp_path / "a.txt"; p.write_text("hello world", encoding="utf-8")
    assert main([str(p), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {"tokens", "cost_usd"} and len(data["cost_usd"]) == 5

def test_main_out_tokens_raise_cost(tmp_path, capsys):
    p = tmp_path / "a.txt"; p.write_text("hello", encoding="utf-8")
    main([str(p), "--json"]); base = json.loads(capsys.readouterr().out)["cost_usd"]["gpt-4o"]
    main([str(p), "--json", "--out", "1000000"]); more = json.loads(capsys.readouterr().out)["cost_usd"]["gpt-4o"]
    assert more > base

# --- custom price tables (0.3.0) ---
from tokenwise import load_prices, PRICES

def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)

def test_prices_adds_a_model(tmp_path):
    t = load_prices(_write(tmp_path, "p.json", {"my-local": [1.0, 2.0]}))
    assert t["my-local"] == (1.0, 2.0)
    assert abs(cost(1_000_000, 0, "my-local", t) - 1.0) < 1e-9

def test_prices_overrides_a_default(tmp_path):
    t = load_prices(_write(tmp_path, "p.json", {"gpt-4o": [0.0, 0.0]}))
    assert cost(1_000_000, 1_000_000, "gpt-4o", t) == 0.0
    assert PRICES["gpt-4o"] == (2.50, 10.00)          # the default table is untouched

def test_prices_accepts_ints_and_floats(tmp_path):
    t = load_prices(_write(tmp_path, "p.json", {"a": [1, 2.5]}))
    assert t["a"] == (1.0, 2.5)

@pytest.mark.parametrize("bad", [{"a": [1]}, {"a": 1}, {"a": ["1", 2]}, {"a": [True, 2]},
                                 {"a": [-1, 2]}, {"a": {"in": 1}}, [], {}, None])
def test_prices_rejects_bad_shapes(tmp_path, bad):
    with pytest.raises(ValueError):
        load_prices(_write(tmp_path, "bad.json", bad))

def test_prices_missing_file(tmp_path):
    with pytest.raises(ValueError, match="no such file"):
        load_prices(str(tmp_path / "nope.json"))

def test_prices_directory(tmp_path):
    with pytest.raises(ValueError, match="is a directory"):
        load_prices(str(tmp_path))

def test_prices_not_json(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_prices(str(p))

def test_prices_invalid_utf8(tmp_path):
    p = tmp_path / "x.json"
    p.write_bytes(b'{"a": [1, 2]}\xff')
    with pytest.raises(ValueError, match="UTF-8"):
        load_prices(str(p))

def test_prices_bom_file_is_accepted(tmp_path):
    p = tmp_path / "x.json"
    p.write_bytes(b'\xef\xbb\xbf{"a": [1, 2]}')
    assert load_prices(str(p))["a"] == (1.0, 2.0)

def test_cli_prices_flag_shows_custom_model(tmp_path, capsys):
    p = tmp_path / "t.txt"; p.write_text("hello world", encoding="utf-8")
    f = _write(tmp_path, "p.json", {"my-model": [3.0, 6.0]})
    assert main([str(p), "--prices", f, "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "my-model" in data["cost_usd"]
    assert len(data["cost_usd"]) == len(PRICES) + 1

def test_cli_prices_flag_override(tmp_path, capsys):
    p = tmp_path / "t.txt"; p.write_text("hello world", encoding="utf-8")
    f = _write(tmp_path, "p.json", {"gpt-4o": [0, 0]})
    assert main([str(p), "--prices", f, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cost_usd"]["gpt-4o"] == 0.0

def test_cli_bad_prices_is_one_clean_line(tmp_path, capsys):
    p = tmp_path / "t.txt"; p.write_text("hello", encoding="utf-8")
    f = tmp_path / "p.json"; f.write_text("nope", encoding="utf-8")
    rc = main([str(p), "--prices", str(f)])
    err = capsys.readouterr().err
    assert rc == 2 and err.startswith("tokenwise: ") and "Traceback" not in err

def test_cli_prices_help(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--help"])
    assert e.value.code == 0
    assert "--prices" in capsys.readouterr().out
