"""Opens the terminal-ended way to FAST_MASKS (it only takes Engine::Auto, which nothing public asks for)."""
import sys
p = sys.argv[1] + "/src/public_api/module.rs"; t = open(p, encoding="utf-8", newline="").read()
assert t.count("&& requested == Engine::Auto;") == 1 and t.count("if requested == Engine::Auto && !any_retained") == 1
t = t.replace("&& requested == Engine::Auto;", "&& matches!(requested, Engine::Auto | Engine::ParserDwa);").replace("if requested == Engine::Auto && !any_retained", "if matches!(requested, Engine::Auto | Engine::ParserDwa) && !any_retained")
open(p, "w", encoding="utf-8", newline="").write(t)
