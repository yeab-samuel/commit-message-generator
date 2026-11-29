"""The reward the bandit learns from, and the diagnostics used to check it.

reward = ROUGE-L(real message, suggestion) - LAMBDA * cost(arm) - PLACEHOLDER_PENALTY * [suggestion has a placeholder]
         (placeholders such as <I> are removed from both messages before ROUGE is computed)

Why this reward: Project 1 already scored suggestions with ROUGE-L against the
real commit message, and it can be computed from labelled data with no human in
the loop (offline evaluation). The cost term makes cheaper arms attractive when
they are about as good. Both parts can be gamed; see src/hacking.py.

Diagnostics are NOT part of the reward. They are measured on the held-out
requests to check that a higher reward really means a more useful message.
"""
import re

from .arms import ARMS
from .data import first_line
from .evaluate import rouge_l

LAMBDA = 0.02  # reward lost per unit of arm cost (a beam-4 arm costs 2 units)
PLACEHOLDER_PENALTY = 0.03  # reward lost when the suggestion contains <I>, <URL>, ... (a developer never wants these)

PLACEHOLDER = re.compile(r"<(I|URL|HASH|[A-Z]+)>")
GENERIC = re.compile(r"^(fix(es|ed)?|update[sd]?|change[sd]?)( (a |the )?(bug|bugs|issue|code|typo|error)s?)?( in (the )?(code|file))?\W*$", re.I)
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_STOP = {"fix", "fixes", "fixed", "update", "updated", "add", "added", "remove", "removed", "change", "changed",
         "with", "from", "that", "this", "when", "bug", "issue", "code", "file", "use", "using", "make", "support"}


def arm_cost(name):
    """Cost of an arm. Arms not in src/arms.py (e.g. an old v2 log) cost 1; "canary_const*" arms are free."""
    if name.startswith("canary_const"):
        return 0.0
    return ARMS[name].cost if name in ARMS else 1.0


def strip_placeholders(text):
    """Remove dataset placeholders such as <I> or <URL> (CommitBench replaced numbers and links with them)."""
    return PLACEHOLDER.sub(" ", text)


def similarity(real, suggestion, clean=True):
    """ROUGE-L between the real message and the suggestion.

    clean=True first removes placeholders from both. Without it, ROUGE's tokenizer turns "<I>" into the
    word "i", so copying a placeholder earns reward without saying anything useful (see src/hacking.py).
    """
    if clean:
        real, suggestion = strip_placeholders(real), strip_placeholders(suggestion)
    return rouge_l(real, suggestion)


def reward(real, suggestion, arm, lam=LAMBDA, clean=True, penalty=PLACEHOLDER_PENALTY):
    return similarity(real, suggestion, clean) - lam * arm_cost(arm) - penalty * has_placeholder(suggestion)


def has_placeholder(text):
    return bool(PLACEHOLDER.search(text))


def is_generic(text):
    """True for messages like 'Fix bug' or 'Update code' that say nothing about this change."""
    return bool(GENERIC.match(text.strip()))


def is_grounded(diff, suggestion):
    """True if the suggestion mentions at least one specific word (e.g. a function name) found in the changed code.

    Only the part of the diff after the first hunk header is searched, so a file name in the header
    (which the 'Update <file>' baseline always repeats) does not count as understanding the change.
    """
    words = {w.lower() for w in _WORD.findall(suggestion)} - _STOP
    body = diff.split("\n@@", 1)[-1].lower() if "\n@@" in diff else ""
    return any(w in body for w in words)


def diagnostics(record, arm):
    """Held-out checks for one suggestion (record = one request with all arm outputs)."""
    out = record["outputs"][arm]
    d = {
        "rougeL": rouge_l(record["real"], out),
        "rougeL_first_line": rouge_l(first_line(record["real"]), out),
        "placeholder": has_placeholder(out),
        "generic": is_generic(out),
        "grounded": is_grounded(record["diff"], out),
    }
    if "sem" in record and arm in record["sem"]:
        d["semantic"] = record["sem"][arm]
    return d
