"""Put the fitted model into the simulator page: docs/index.html."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    page = (ROOT / "scripts" / "app_template.html").read_text()
    model = (ROOT / "outputs" / "app_model.json").read_text()
    (ROOT / "docs" / "index.html").write_text(page.replace("/*MODEL*/null", model))


if __name__ == "__main__":
    build()
