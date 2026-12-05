"""Build a small Python/coding reference pack for LSLM: syntax + common stdlib and library functions.

    uv run python scripts/build_code_pack.py        # -> packs/pyref

The articles are short reference cards ("how do I ...") written as plain text, so LSLM can retrieve
them and answer from them with citations, exactly like it does for Wikipedia facts.
"""
import datetime
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from app.packs import PackWriter  # noqa: E402

TODAY = datetime.date.today().isoformat()

# Each entry: title, then a list of (section, text) chunks.
ARTICLES = [
    ("Read a CSV file", [
        ("pandas", "pandas.read_csv(path) reads a CSV into a DataFrame. Example: import pandas as pd; df = pd.read_csv('data.csv'). Use sep= for a different delimiter and header=None when there is no header row."),
        ("stdlib", "The csv module reads a CSV without pandas: import csv; with open('data.csv') as f: rows = list(csv.reader(f)). csv.DictReader(f) returns each row as a dict keyed by the header."),
    ]),
    ("Read a JSON file", [
        ("stdlib", "json.load(f) parses JSON from an open file; json.loads(s) parses a string. Example: import json; with open('data.json') as f: d = json.load(f). json.dumps(obj) serializes an object back to a JSON string."),
    ]),
    ("Make an HTTP request", [
        ("requests", "requests.get(url) fetches a page and returns a Response; .status_code is the HTTP status, .text the body, .json() the parsed JSON. Example: import requests; r = requests.get('https://api.example.com'); print(r.json())."),
        ("stdlib", "urllib.request.urlopen(url) fetches a URL without the requests library: from urllib.request import urlopen; body = urlopen(url).read()."),
    ]),
    ("Write to a file", [
        ("stdlib", "open(path, 'w') opens for writing, 'a' appends, 'r' reads. Use a with block so the file closes itself: with open('out.txt', 'w') as f: f.write('hello'). Read everything with open(path).read()."),
    ]),
    ("List comprehension", [
        ("syntax", "A list comprehension builds a list in one line: [expr for x in iterable if cond]. Example: squares = [x*x for x in range(10) if x % 2 == 0]."),
    ]),
    ("Dictionary", [
        ("syntax", "A dict maps keys to values: d = {'a': 1, 'b': 2}. Read with d['a'], add with d['c'] = 3, check with 'a' in d, iterate with for k, v in d.items(). d.get(key, default) returns default when the key is missing."),
    ]),
    ("Sort a list", [
        ("stdlib", "sorted(iterable) returns a new sorted list; list.sort() sorts in place. sorted(xs, key=len) sorts by a key function; reverse=True sorts descending. Example: sorted(names, key=str.lower)."),
    ]),
    ("Loop over a list", [
        ("syntax", "for x in xs: runs once per element. for i, x in enumerate(xs): gives the index and the value. range(n) yields 0..n-1. break exits the loop, continue skips to the next item."),
    ]),
    ("Define a function", [
        ("syntax", "def name(args): defines a function; return sends a value back. Example: def add(a, b): return a + b. Default arguments: def f(x, y=0). Keyword arguments: f(y=2, x=1)."),
    ]),
    ("Handle an exception", [
        ("syntax", "try: ... except SomeError as e: ... runs the handler when the error is raised. finally: always runs. Example: try: x = 1/0 except ZeroDivisionError: print('bad')."),
    ]),
    ("String methods", [
        ("stdlib", "s.split() splits on whitespace, s.strip() trims, s.lower() / s.upper() change case, s.replace(a, b) substitutes, s.startswith(x) / s.endswith(x) test, 'sep'.join(xs) joins a list into one string."),
    ]),
    ("Import a module", [
        ("syntax", "import name loads a module; from name import thing loads one name; import name as alias renames it. Example: import os; from pathlib import Path."),
    ]),
    ("Work with paths", [
        ("pathlib", "pathlib.Path('dir/file.txt') is a path object. p.exists() checks, p.read_text() reads, p.write_text(s) writes, p.parent is the folder, p.name the filename, p.suffix the extension. Example: from pathlib import Path; Path('a/b').mkdir(parents=True, exist_ok=True)."),
    ]),
    ("Run a shell command", [
        ("stdlib", "subprocess.run(['cmd', 'arg'], capture_output=True, text=True) runs a command and returns a result with .stdout, .stderr and .returncode. Example: import subprocess; r = subprocess.run(['ls', '-l'], capture_output=True, text=True); print(r.stdout)."),
    ]),
    ("Regular expression", [
        ("stdlib", "import re; re.search(pattern, text) finds the first match, re.findall(pattern, text) returns all matches, re.sub(pattern, repl, text) replaces. Example: re.findall(r'\\d+', 'a1 b22') returns ['1', '22']."),
    ]),
    ("Command-line arguments", [
        ("stdlib", "import sys; sys.argv is the list of arguments, sys.argv[0] is the script name. argparse builds a real CLI: parser = argparse.ArgumentParser(); parser.add_argument('name'); args = parser.parse_args()."),
    ]),
    ("Date and time", [
        ("stdlib", "datetime.datetime.now() is the current moment; .strftime('%Y-%m-%d') formats it; datetime.timedelta(days=1) is a difference. Example: from datetime import datetime; print(datetime.now().strftime('%Y-%m-%d'))."),
    ]),
    ("Send an email", [
        ("stdlib", "smtplib sends mail over SMTP. Example: import smtplib; with smtplib.SMTP('smtp.example.com', 587) as s: s.starttls(); s.login(user, password); s.sendmail(frm, to, msg)."),
    ]),
    ("Parse HTML", [
        ("beautifulsoup", "BeautifulSoup(html, 'html.parser') parses HTML. soup.find('a') finds the first <a>, soup.find_all('a') all of them, tag.get('href') reads an attribute, tag.text the text. Example: from bs4 import BeautifulSoup."),
    ]),
    ("Query a database", [
        ("sqlite3", "sqlite3.connect('db.sqlite') opens a database; conn.execute('SELECT ...') runs SQL; cursor.fetchall() returns rows. Example: import sqlite3; conn = sqlite3.connect('x.db'); rows = conn.execute('SELECT * FROM t').fetchall()."),
    ]),
    ("Virtual environment", [
        ("tooling", "python -m venv .venv creates an isolated environment; source .venv/bin/activate enters it (Windows: .venv\\Scripts\\activate). pip install package installs into it. uv is a faster alternative: uv venv and uv pip install."),
    ]),
    ("Install a package", [
        ("tooling", "pip install package installs from PyPI; pip install -r requirements.txt installs everything listed in the file. uv pip install package does the same, faster. requirements.txt lists one package per line, optionally with ==version."),
    ]),
    ("Git basics", [
        ("tooling", "git init starts a repo; git add . stages; git commit -m 'msg' saves; git push uploads; git pull downloads; git status shows changes; git log shows history; git checkout -b name makes a branch."),
    ]),
    ("Class and object", [
        ("syntax", "class Name: defines a class; def __init__(self, ...) is the constructor; methods take self. Example: class Point: def __init__(self, x, y): self.x = x; self.y = y. Create with Point(1, 2)."),
    ]),
    ("Read arguments from stdin", [
        ("stdlib", "sys.stdin reads standard input line by line: for line in sys.stdin: print(line). input() reads one line from the user."),
    ]),
]


def main():
    out = os.path.join(ROOT, "packs", "pyref")
    w = PackWriter(out, meta={
        "name": "Python reference",
        "description": "Short reference cards for Python: syntax, stdlib and common libraries",
        "license": "CC0 (public domain)",
        "source": "hand-written reference",
        "created": TODAY,
    })
    for title, chunks in ARTICLES:
        w.add(title, chunks)
    docs, chunks = w.close()
    print(f"built packs/pyref: {docs} articles, {chunks} chunks")


if __name__ == "__main__":
    main()
