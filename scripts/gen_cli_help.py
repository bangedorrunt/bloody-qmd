#!/usr/bin/env python3
"""Regenerate src/cli/help.blood from fixtures/cli/help/*.txt."""
import os
mapping = {
 "root": "root", "add": "add", "collection": "collection",
 "collection-add": "collection add", "collection-list": "collection list",
 "collection-remove": "collection remove", "collection-rm": "collection rm",
 "collection-rename": "collection rename", "collection-mv": "collection mv",
 "collections": "collections", "remove": "remove", "index": "index",
 "update": "update", "context": "context", "context-add": "context add",
 "context-remove": "context remove", "context-rm": "context rm",
 "context-list": "context list", "context-check": "context check",
 "search": "search", "vsearch": "vsearch", "query": "query",
 "embed": "embed", "get": "get", "multi-get": "multi-get", "ls": "ls",
 "cleanup": "cleanup", "status": "status", "doctor": "doctor",
 "mcp": "mcp", "mcp-stop": "mcp stop", "serve": "serve", "pull": "pull",
 "models": "models", "models-setup": "models setup", "models-list": "models list",
 "models-clean": "models clean", "models-pull": "models pull", "sql": "sql",
 "snapshot": "snapshot", "help": "help",
}
def esc(s):
    return s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\t', '\\t').replace('$', '$$')
entries = []
for fname, key in mapping.items():
    text = open(f"fixtures/cli/help/{fname}.txt").read()
    usage = ""
    for line in text.splitlines():
        if line.startswith("Usage: "):
            usage = line[len("Usage: "):]
            break
    usage_req = usage.replace("[OPTIONS] ", "").replace(" [OPTIONS]", "")
    entries.append((key, text, usage, usage_req))
out = ["namespace qmd.cli.help", "",
       "// Generated from fixtures/cli/help/*.txt (captured from the Rust qmd v1.3.0 binary).",
       "// Do not edit by hand; regenerate with scripts/gen_cli_help.py.", ""]
out.append("pub fn help_text(path: str) -> str {")
for key, text, usage, usage_req in entries:
    out.append(f'    if path == "{esc(key)}" {{ return "{esc(text)}" }}')
out += ['    ""', "}", ""]
out.append("pub fn usage_line(path: str) -> str {")
for key, text, usage, usage_req in entries:
    out.append(f'    if path == "{esc(key)}" {{ return "{esc(usage)}" }}')
out += ['    ""', "}", ""]
out.append("pub fn usage_required(path: str) -> str {")
for key, text, usage, usage_req in entries:
    out.append(f'    if path == "{esc(key)}" {{ return "{esc(usage_req)}" }}')
out += ['    ""', "}", ""]
out.append("pub fn version_text(path: str) -> str {")
out.append('    if path == "root" { return "qmd 1.4.0\\n" }')
out.append('    let slug: str = path.replace(" ", "-")')
out.append('    "qmd-${slug} 1.4.0\\n"')
out.append("}")
open("src/cli/help.blood", "w").write("\n".join(out) + "\n")
print("wrote", len(entries), "entries")
