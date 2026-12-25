"""Copy the example method into the working directory, as the start of a method of your own."""

import argparse
import importlib.util
import keyword
import pathlib
import sys

from jepa_playground.config import shipped_configs

EXAMPLE = pathlib.Path(__file__).parent / "example"
FILES = ("__init__.py", "train.py", "config.yaml")


def check_name(name: str) -> None:
    """Raises ValueError, in one line, unless a method called name can be made in the working directory."""

    if not (name.isascii() and name.isidentifier()) or keyword.iskeyword(name):
        raise ValueError(
            f"{name!r} cannot name a Python package. Use letters, digits and underscores, starting with a letter, "
            "e.g. my_jepa."
        )
    if name in shipped_configs():
        raise ValueError(f"{name} is a method the toolkit ships. Choose another name, e.g. my_{name}.")
    if pathlib.Path(name).exists():
        raise ValueError(f"{name} already exists in this directory. Choose another name.")
    if name in sys.modules or importlib.util.find_spec(name) is not None:
        raise ValueError(f"Python already has a module called {name}. Choose another name.")


def copy_example(name: str) -> pathlib.Path:
    """Copies the example into a new folder called name, with its import path, paths and run renamed to match."""

    folder = pathlib.Path(name)
    texts = {file: (EXAMPLE / file).read_text() for file in FILES}
    folder.mkdir()
    for file, text in texts.items():
        for old, new in (
            ("jepa_playground.example", name),
            ("jepa_playground/example", name),
            ("example_fake", f"{name}_fake"),
        ):
            text = text.replace(old, new)
        (folder / file).write_text(text)
    return folder


def main() -> None:
    """Copies the example under the name on the command line and prints what to run next."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="the folder to make, which is also the method's import path, e.g. my_jepa")
    name = parser.parse_args().name
    try:
        check_name(name)
        folder = copy_example(name)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    train = f"jepa-playground train {folder / 'config.yaml'}"
    print(
        f"wrote {folder / 'train.py'} and {folder / 'config.yaml'}, a small JEPA to change\n\n"
        "To check that it runs, on random images:\n\n"
        f"  {train}\n"
        f"  jepa-playground eval runs/{name}_fake\n\n"
        "To train it on CIFAR-10, which downloads on first use:\n\n"
        f"  {train} data.fake_data=false data.num_workers=4 optimization.epochs=100 run.name={name}_cifar10"
    )


if __name__ == "__main__":
    main()
