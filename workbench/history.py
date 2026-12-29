"""Undo and redo for what isn't an edit of one slide: the database (Trash, folders, names), slide labels, clusters,
models, deleted runs.

A slide's annotations and cells keep their own history (annotations.AnnotationDoc). Every step, there and here, is
stamped with its place in time, so Ctrl+Z takes back whichever came last (MainWindow.undo), and a new edit anywhere
ends what could be redone."""
import itertools

_clock = itertools.count(1)
_last_edit = 0


class Step(tuple):
    """(label, how to put it back), with when it was made."""
    stamp = 0


def step(label, payload, new=True):
    """A history entry. `new`: a fresh edit (as against the other half of an undo or redo)."""
    global _last_edit
    s = Step((label, payload))
    s.stamp = next(_clock)
    if new:
        _last_edit = s.stamp
    return s


def can_redo(s):
    """An undone step can be redone until something new is done."""
    return s is not None and s.stamp > _last_edit


class Action:
    """One undoable action as two functions. Applying it runs the first and returns the action the other way round."""

    def __init__(self, undo, redo):
        self.undo, self.redo = undo, redo

    def apply(self):
        self.undo()
        return Action(self.redo, self.undo)


class History:
    LIMIT = 200

    def __init__(self):
        self.done, self.undone = [], []

    def push(self, label, undo, redo):
        """Record an action already carried out: `undo()` takes it back, `redo()` does it again."""
        self.done.append(step(label, Action(undo, redo)))
        del self.done[:-self.LIMIT]
        self.undone.clear()

    @staticmethod
    def run(src, dst):
        label, action = src.pop()
        dst.append(step(label, action.apply(), new=False))
        return label
