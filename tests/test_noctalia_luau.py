"""Syntax, long-bracket lexer, and POSIX shell dry-run tests for Noctalia Luau launcher helpers."""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOCTALIA_DIR = REPO_ROOT / "mediadig"
SHARED_LUAU = NOCTALIA_DIR / "shared.luau"


def _lex_luau_tokens(src: str) -> list[tuple[str, str, int]]:
    """Strict Luau lexer for comments, quoted strings, long-bracket strings, and word tokens.

    Follows Lua/Luau long-bracket delimiter rules: `[` + `=`*k + `[` closes ONLY on `]` + `=`*k + `]`.
    """
    tokens: list[tuple[str, str, int]] = []
    i = 0
    n = len(src)
    line = 1

    def _match_open_long_bracket(pos: int) -> tuple[int, int] | None:
        if pos >= n or src[pos] != "[":
            return None
        j = pos + 1
        while j < n and src[j] == "=":
            j += 1
        if j < n and src[j] == "[":
            return j - pos - 1, j + 1
        return None

    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue

        # Comments (-- single line or --[=*[ long comment ]=*])
        if ch == "-" and i + 1 < n and src[i + 1] == "-":
            lb = _match_open_long_bracket(i + 2)
            if lb is not None:
                level, content_start = lb
                close_delim = "]" + ("=" * level) + "]"
                end = src.find(close_delim, content_start)
                if end == -1:
                    raise SyntaxError(f"unterminated long comment at line {line}")
                line += src[i : end + len(close_delim)].count("\n")
                i = end + len(close_delim)
            else:
                nl = src.find("\n", i + 2)
                i = n if nl == -1 else nl
            continue

        # Long-bracket string [=*[ ... ]=*]
        lb = _match_open_long_bracket(i)
        if lb is not None:
            level, content_start = lb
            close_delim = "]" + ("=" * level) + "]"
            end = src.find(close_delim, content_start)
            if end == -1:
                raise SyntaxError(f"unterminated long string at line {line}")
            body = src[content_start:end]
            if body.startswith("\n"):
                body = body[1:]
            tokens.append(("long_string", body, line))
            line += src[i : end + len(close_delim)].count("\n")
            i = end + len(close_delim)
            continue

        # Quoted string
        if ch in ('"', "'"):
            quote = ch
            start_line = line
            j = i + 1
            buf: list[str] = []
            while j < n:
                c = src[j]
                if c == "\\":
                    if j + 1 >= n:
                        raise SyntaxError(f"unterminated escape at line {start_line}")
                    buf.append(src[j : j + 2])
                    if src[j + 1] == "\n":
                        line += 1
                    j += 2
                    continue
                if c == "\n":
                    raise SyntaxError(f"unterminated string at line {start_line}")
                if c == quote:
                    tokens.append(("string", "".join(buf), start_line))
                    i = j + 1
                    break
                buf.append(c)
                j += 1
            else:
                raise SyntaxError(f"unterminated string at line {start_line}")
            continue

        # Identifier / keyword
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(("word", src[i:j], line))
            i = j
            continue

        # Number
        if ch.isdigit():
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] in "._"):
                j += 1
            tokens.append(("number", src[i:j], line))
            i = j
            continue

        tokens.append(("sym", ch, line))
        i += 1

    return tokens


def _extract_script_from_shared_luau() -> str:
    src = SHARED_LUAU.read_text(encoding="utf-8")
    tokens = _lex_luau_tokens(src)
    for idx in range(len(tokens) - 3):
        t0, t1, t2, t3 = tokens[idx : idx + 4]
        if (
            t0[:2] == ("word", "local")
            and t1[:2] == ("word", "SCRIPT")
            and t2[:2] == ("sym", "=")
            and t3[0] == "long_string"
        ):
            return t3[1]
    raise AssertionError("Could not locate `local SCRIPT = [=[...]=]` in shared.luau")


def test_luau_long_bracket_lexer_catches_double_bracket_sed_bug() -> None:
    broken = 'local SCRIPT = [[\nport=$(sed -n \'s/^[[:space:]]*"port".*/\\1/p\' "$f")\n]]\n'
    # Premature `]]` inside `[[:space:]]` terminates the long string mid-line and triggers a SyntaxError
    with pytest.raises(SyntaxError, match="unterminated string"):
        _lex_luau_tokens(broken)


def test_all_noctalia_luau_files_lex_cleanly_and_script_is_complete() -> None:
    for path in sorted(NOCTALIA_DIR.glob("*.luau")):
        src = path.read_text(encoding="utf-8")
        tokens = _lex_luau_tokens(src)
        assert tokens, f"{path.name} unexpectedly empty"
        # Check bracket/brace/paren balance across non-string/non-comment tokens
        stack: list[tuple[str, int]] = []
        pairs = {"(": ")", "{": "}", "[": "]"}
        closers = set(pairs.values())
        for kind, val, ln in tokens:
            if kind != "sym":
                continue
            if val in pairs:
                stack.append((pairs[val], ln))
            elif val in closers:
                assert stack and stack[-1][0] == val, f"{path.name}:{ln}: mismatched {val!r}"
                stack.pop()
        assert not stack, f"{path.name}: unclosed delimiters {stack}"

    raw_shared = SHARED_LUAU.read_text(encoding="utf-8")
    assert re.search(r"local\s+SCRIPT\s*=\s*\[=\[", raw_shared), "SCRIPT must use [=[...]=] delimiters"

    script_body = _extract_script_from_shared_luau()
    assert "[[:space:]]" in script_body
    assert ']=]' not in script_body
    assert '"http://127.0.0.1:${port}/v1/search"' in script_body
    assert "Authorization: Bearer" in script_body

    # If real Luau analyzer/runtime is installed on host, run it too.
    for tool in ("luau-analyze", "luau"):
        exe = shutil.which(tool)
        if exe is not None:
            cmd = [exe, str(SHARED_LUAU)] if tool == "luau-analyze" else [exe, "--compile=binary", str(SHARED_LUAU)]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"{tool} failed: {res.stdout}\n{res.stderr}"


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("sh") is None, reason="POSIX /bin/sh required")
def test_shared_luau_script_shell_syntax_and_dry_run(tmp_path: Path) -> None:
    script_body = _extract_script_from_shared_luau()

    # 1. POSIX sh syntax check
    syn = subprocess.run(["sh", "-n", "-c", script_body], capture_output=True, text=True, check=False)
    assert syn.returncode == 0, f"sh -n failed: {syn.stderr}"

    # 2. Functional dry-run with stub curl capturing argv + stdin config
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    capture_file = tmp_path / "curl_capture.txt"
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        f'out="{capture_file}"\n'
        'printf "ARGV:" > "$out"\n'
        'for a in "$@"; do printf " [%s]" "$a" >> "$out"; done\n'
        'printf "\\nSTDIN:\\n" >> "$out"\n'
        'cat >> "$out"\n'
        'printf \'{"results":[]}\\n\'\n',
        encoding="utf-8",
    )
    fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IEXEC)

    xdg = tmp_path / "xdg"
    (xdg / "mediadig").mkdir(parents=True)
    daemon_json = xdg / "mediadig" / "daemon.json"
    token = "Tok_ABC-123_xyz"
    daemon_json.write_text(
        json.dumps({"port": 41234, "token": token, "pid": 1234}, indent=2) + "\n",
        encoding="utf-8",
    )

    env = {
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        "XDG_RUNTIME_DIR": str(xdg),
        "HOME": str(tmp_path / "empty_home"),
    }
    res = subprocess.run(
        ["/bin/sh", "-c", script_body, "mediadig", "orange cat", "10", "0.5"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == '{"results":[]}'
    captured = capture_file.read_text(encoding="utf-8")
    argv_line, _, stdin_part = captured.partition("\nSTDIN:\n")
    # Token must be passed via stdin (-K -), never exposed in argv
    assert token not in argv_line
    assert "[http://127.0.0.1:41234/v1/search]" in argv_line
    assert "[q=orange cat]" in argv_line
    assert "[n=10]" in argv_line
    assert "[min=0.5]" in argv_line
    assert f'header = "Authorization: Bearer {token}"' in stdin_part

    # 3. Missing daemon.json exits 7
    daemon_json.unlink()
    res_missing = subprocess.run(
        ["/bin/sh", "-c", script_body, "mediadig", "cat", "5", "0"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_missing.returncode == 7

    # 4. Symlink daemon.json is rejected with exit 7
    target = tmp_path / "real.json"
    target.write_text(json.dumps({"port": 41234, "token": token}), encoding="utf-8")
    daemon_json.symlink_to(target)
    res_symlink = subprocess.run(
        ["/bin/sh", "-c", script_body, "mediadig", "cat", "5", "0"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_symlink.returncode == 7
