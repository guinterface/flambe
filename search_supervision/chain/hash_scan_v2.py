"""Quote-aware '#' scan v2 (Lead 09:10 rule): for every unquoted '#' that starts a comment (line start or after whitespace), flag the line if the comment text contains shell code:
an assignment NAME=, a ';' followed by more text, '$(' or '${', or a '{ ... }' / 'then' / 'fi' / 'done' token. Prints flagged lines as '<n>: <text after #>'. usage: python3 hash_scan_v2.py <file>"""
import re, sys
CODE = re.compile(r"(\b[A-Za-z_][A-Za-z0-9_]*=\S)|(;\s*\S)|(\$\()|(\$\{)|(\b(then|fi|done|esac)\b)")
for n, l in enumerate(open(sys.argv[1]), 1):
    q = None; prev = " "
    for j, c in enumerate(l):
        if q:
            if c == q and l[j - 1] != "\\": q = None
        elif c in "'\"": q = c
        elif c == "#" and prev in " \t" and not l[j:].startswith("#!"):
            t = l[j + 1:].rstrip("\n")
            if CODE.search(t): print(f"{n}: {t[:160]}")
            break
        prev = c
