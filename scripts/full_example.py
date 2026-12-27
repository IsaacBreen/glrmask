"""full_example.py README LANGUAGE OUT: writes the first code block under "Full example"."""
import re, sys
text = open(sys.argv[1], encoding="utf-8").read().split("<summary>Full example</summary>", 1)[1]
code = re.search(r"```" + sys.argv[2] + r"\n(.*?)```", text, re.S).group(1)
open(sys.argv[3], "w", encoding="utf-8").write(code)
print(code.count("\n"), "lines")
