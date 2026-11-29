"""What the bandit sees about a request (its "context"): size and kind of the change."""


def diff_stats(diff):
    lines = diff.split("\n")
    added = sum(1 for l in lines if l.startswith("+") and not l.startswith("+++"))
    removed = sum(1 for l in lines if l.startswith("-") and not l.startswith("---"))
    return added, removed


def context(diff):
    """A small tuple (size bucket, change kind) -> 9 possible contexts.

    size: 0 under 600 characters, 1 under 1200, 2 longer.
    kind: 0 mostly additions, 1 mostly deletions, 2 mixed.
    """
    added, removed = diff_stats(diff)
    size = 0 if len(diff) < 600 else 1 if len(diff) < 1200 else 2
    if removed == 0 or added >= 3 * removed:
        kind = 0
    elif added == 0 or removed >= 3 * added:
        kind = 1
    else:
        kind = 2
    return (size, kind)
