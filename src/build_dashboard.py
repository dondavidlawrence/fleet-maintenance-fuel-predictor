"""Put output/results.json into the dashboard template.

Writes dashboard/index.html, one self-contained page you can open in any
browser (no server needed).

Usage:  python src/build_dashboard.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    data = (ROOT / "output" / "results.json").read_text()
    # Keep the JSON from closing the <script> tag early.
    data = data.replace("</", "<\\/")
    html = (ROOT / "dashboard" / "template.html").read_text()
    out = ROOT / "dashboard" / "index.html"
    out.write_text(html.replace("/*__DATA__*/", data))
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
