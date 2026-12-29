"""Slide labels: values you give whole slides under a name you choose ("Response": Responder / Non-responder;
"Patient": an ID), kept in DIVA's database by slide (the key annotations, cells and runs use). MIL classification
trains on them; "Patient" keeps one patient's slides together when a model is checked."""

PATIENT = "Patient"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS slide_labels (
    slide TEXT NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL, PRIMARY KEY (slide, field));
"""


class LabelStore:
    def __init__(self, store):
        self.store = store
        store.db.executescript(_SCHEMA)
        rows = store.db.execute("SELECT slide, field, value FROM slide_labels").fetchall()
        self._v = {}                                   # field -> {slide key: value}
        for sl, f, v in rows:
            self._v.setdefault(f, {})[sl] = v
        self.listeners = []
        self.record = lambda label, undo, redo: None   # the main window's undo history

    def forget(self, keys):
        """Slides deleted for good: their labels are gone from the database; drop them here too."""
        for d in self._v.values():
            for k in keys:
                d.pop(k, None)
        for f in list(self.listeners):
            f()

    def fields(self):
        """Every label name in use, Patient last."""
        out = sorted((f for f, d in self._v.items() if d and f != PATIENT), key=str.casefold)
        return out + ([PATIENT] if self._v.get(PATIENT) else [])

    def values(self, field):
        """{slide key: value} for a label name."""
        return dict(self._v.get(field, {}))

    def value(self, key, field):
        return self._v.get(field, {}).get(key, "")

    def set(self, keys, field, value):
        """Give these slides this value ("" takes it away)."""
        field, value = field.strip(), value.strip()
        if not field:
            return
        keys = list(keys)
        before = {k: self.value(k, field) for k in keys}
        if any(v != value for v in before.values()):
            def back():
                for v in set(before.values()):
                    self._set([k for k, was in before.items() if was == v], field, v)
            self.record(f"set {field}" if value else f"clear {field}", back, lambda: self._set(keys, field, value))
        self._set(keys, field, value)

    def _set(self, keys, field, value):
        d = self._v.setdefault(field, {})
        ops = []
        for k in keys:
            if value:
                d[k] = value
                ops.append(("INSERT OR REPLACE INTO slide_labels (slide, field, value) VALUES (?,?,?)", (k, field, value)))
            else:
                d.pop(k, None)
                ops.append(("DELETE FROM slide_labels WHERE slide=? AND field=?", (k, field)))
        if ops:
            self.store.submit(ops, versioned=False)
        for f in list(self.listeners):
            f()
