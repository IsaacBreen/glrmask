"""Render tested Markdown snippets without their hidden setup."""
def visible_example(markdown):
    lines = markdown.splitlines()
    language = lines[0][3:]
    assert lines[0].startswith("```") and lines[-1] == "```"
    visible = [lines[0]]
    hidden = False
    for line in lines[1:-1]:
        if line in ("# [hidden]", "// [hidden]"):
            assert not hidden
            hidden = True
        elif line in ("# [/hidden]", "// [/hidden]"):
            assert hidden
            hidden = False
        elif not hidden and not (language == "rust" and (line == "#" or line.startswith("# "))):
            visible.append(line)
    assert not hidden
    return "\n".join([*visible, lines[-1]])

def full_example(markdown):
    """Return the exact runnable example, removing only authoring markers."""
    lines = markdown.splitlines()
    rust = lines[0] == "```rust"
    result = [line[2:] if rust and line.startswith("# ") else "" if rust and line == "#" else line
              for line in lines if line not in ("# [hidden]", "# [/hidden]", "// [hidden]", "// [/hidden]")]
    # Rust excerpts omit the main wrapper. Indent its body in the runnable
    # program without changing any multiline raw-string literal bytes.
    if rust and "fn main() -> glrmask::Result<()> {" in result:
        start = result.index("fn main() -> glrmask::Result<()> {") + 1
        raw = False
        for i in range(start, len(result) - 2):
            line = result[i]
            if raw:
                if '"#' in line:
                    raw = False
                continue
            if line:
                result[i] = "    " + line
            if 'r#"' in line and '"#' not in line.split('r#"', 1)[1]:
                raw = True
    return "\n".join(result)


def expandable_example(markdown):
    short, full = visible_example(markdown), full_example(markdown)
    if short == full:
        return short
    return short + "\n\n<details>\n<summary>Full example</summary>\n\n" + full + "\n\n</details>"
