"""Backend modules for the Fake News Detector.

The preprocessing and embedding modules are loaded from their notebooks.
"""
import importlib.abc
import importlib.util
import json
from pathlib import Path
import sys


class NotebookLoader(importlib.abc.InspectLoader):
    def __init__(self, path, name):
        self.path = path
        self.name = name

    def get_filename(self, fullname):
        return str(self.path)

    def is_package(self, fullname):
        return False

    def get_source(self, fullname):
        notebook = json.loads(self.path.read_text(encoding="utf-8"))
        cells = ["".join(cell["source"]) for cell in notebook["cells"]
                 if cell["cell_type"] == "code"]
        source = "\n\n".join(cells)
        if self.name == "embedding":
            source += '\n\nif __name__ == "__main__":\n    main()\n'
        return source

    def get_code(self, fullname):
        return compile(self.get_source(fullname), str(self.path), "exec")


class NotebookFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        modules = {
            __name__ + ".preprocessing": "preprocessing",
            __name__ + ".embedding": "embedding",
        }
        if fullname not in modules:
            return None
        name = modules[fullname]
        notebook = Path(__file__).resolve().parent / (name + ".ipynb")
        return importlib.util.spec_from_file_location(
            fullname, notebook, loader=NotebookLoader(notebook, name)
        )


sys.meta_path.insert(0, NotebookFinder())
