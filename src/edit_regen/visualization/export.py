"""Vector/raster exports, reproducible tables, captions, and paper review books."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from .data import Bundle, sha256, write_json


def tex_escape(value) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "−": "-",
        "→": r"$\rightarrow$",
        "×": r"$\times$",
        "‖": r"$\Vert$",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def number(value, digits=4) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


class Writer:
    def __init__(self, bundle: Bundle, component: str, formats=None):
        self.bundle = bundle
        self.component = component
        self.root = bundle.config["output_root"] / component
        self.root.mkdir(parents=True, exist_ok=True)
        self.formats = formats or bundle.config["formats"]
        self.artifacts = []
        self.book = PdfPages(
            self.root / "figures.pdf",
            metadata={
                "Title": f"ReGen paper: {component.upper()}",
                "CreationDate": None,
                "ModDate": None,
            },
        )

    def figure(
        self,
        section: str,
        name: str,
        fig,
        caption: str,
        *,
        data: pd.DataFrame | None = None,
    ):
        stem = self.root / section / name
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.canvas.draw()
        for extension in self.formats:
            options = (
                {"facecolor": "white", "transparent": False}
                if extension == "png"
                else {"transparent": True}
            )
            if extension == "pdf":
                options["metadata"] = {
                    "Title": name.replace("_", " "),
                    "Subject": caption,
                    "CreationDate": None,
                    "ModDate": None,
                }
            if extension == "svg":
                options["metadata"] = {
                    "Title": name.replace("_", " "),
                    "Description": caption,
                    "Date": None,
                }
            # Preserve exact TeX widths. Cropping would silently change scaling.
            fig.savefig(stem.with_suffix("." + extension), **options)
        self.book.savefig(fig, transparent=True)
        stem.with_suffix(".caption.txt").write_text(caption + "\n")
        if data is not None:
            data.to_csv(stem.with_suffix(".csv"), index=False, float_format="%.17g")
        self.artifacts.append(
            {
                "kind": "figure",
                "section": section,
                "name": name,
                "caption": caption,
                "width_inches": float(fig.get_figwidth()),
                "height_inches": float(fig.get_figheight()),
                "formats": self.formats,
                "data": data is not None,
            }
        )
        plt.close(fig)
        print(f"Rendered {self.component}/{section}/{name}", flush=True)

    def table(
        self,
        section: str,
        name: str,
        headers: list[str],
        rows: list[list],
        caption: str,
        *,
        align=None,
    ):
        directory = self.root / "tables" / section
        directory.mkdir(parents=True, exist_ok=True)
        align = align or ("l" + "r" * (len(headers) - 1))
        head = " & ".join(tex_escape(x) for x in headers) + r" \\"
        body = "\n".join(
            " & ".join(tex_escape(x) for x in row) + r" \\" for row in rows
        )
        label = f"tab:{self.component}-{name.replace('_', '-')}"
        if section == "main":
            tex = (
                r"\begin{table*}[t]"
                + "\n"
                + r"\centering\small\setlength{\tabcolsep}{4pt}"
                + "\n"
                + r"\caption{"
                + tex_escape(caption)
                + "}\n"
                + r"\label{"
                + label
                + "}\n"
                + r"\begin{tabular}{"
                + align
                + "}\n\\toprule\n"
                + head
                + "\n\\midrule\n"
                + body
                + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n"
            )
        else:
            tex = (
                r"\begingroup\small\setlength{\tabcolsep}{4pt}"
                + "\n"
                + r"\begin{longtable}{"
                + align
                + "}\n"
                + r"\caption{"
                + tex_escape(caption)
                + r"}\label{"
                + label
                + r"} \\"
                + "\n\\toprule\n"
                + head
                + "\n\\midrule\n\\endfirsthead\n\\toprule\n"
                + head
                + "\n\\midrule\n\\endhead\n"
                + r"\midrule\multicolumn{"
                + str(len(headers))
                + r"}{r}{\footnotesize Continued on next page} \\"
                + "\n\\endfoot\n\\bottomrule\n\\endlastfoot\n"
                + body
                + "\n\\end{longtable}\n\\endgroup\n"
            )
        (directory / f"{name}.tex").write_text(tex)
        pd.DataFrame(rows, columns=headers).to_csv(
            directory / f"{name}.csv", index=False
        )
        self.artifacts.append(
            {
                "kind": "table",
                "section": section,
                "name": name,
                "caption": caption,
                "rows": len(rows),
                "columns": len(headers),
            }
        )

    def finish(self, *, introduction: str, checks: dict):
        self.book.close()
        figures = [a for a in self.artifacts if a["kind"] == "figure"]
        tables = [a for a in self.artifacts if a["kind"] == "table"]
        manifest = {
            "component": self.component,
            "status": "measured_lineage"
            if self.component == "vae"
            else "historical_poc_mockup",
            "config_sha256": sha256(self.bundle.config["config_path"]),
            "bundle_sha256": sha256(self.bundle.config["data_root"] / "bundle.json"),
            "matplotlib_version": matplotlib.__version__,
            "numpy_version": np.__version__,
            "render_settings": {
                "dpi": self.bundle.config["dpi"],
                "formats": self.formats,
            },
            "code_sha256": {
                p.name: sha256(p)
                for p in Path(__file__).parent.glob("*.py")
                # Tuning the independent paper workflow must not stale a report.
                if not p.name.startswith("paper")
            },
            "artifacts": self.artifacts,
            "validation": checks,
        }
        manifest["output_hashes"] = {
            p.relative_to(self.root).as_posix(): sha256(p)
            for a in self.artifacts
            for p in self._paths(a)
            if p.exists()
        }
        write_json(self.root / "manifest.json", manifest)
        lines = [
            f"# {self.component.upper()} paper artifacts",
            "",
            introduction,
            "",
            "[All figures as a PDF](figures.pdf) · [LaTeX table book source](tables.tex)",
            "",
        ]
        for section in ("main", "appendix", "mockups"):
            selected = [a for a in figures if a["section"] == section]
            if not selected:
                continue
            lines += [f"## {section.capitalize()}", ""]
            for item in selected:
                stem = f"{section}/{item['name']}"
                preview = (
                    f"![{item['name']}]({stem}.png)"
                    if "png" in self.formats
                    else f"[View figure]({stem}.{self.formats[0]})"
                )
                lines += [
                    f"### {item['name'].replace('_', ' ')}",
                    "",
                    preview,
                    "",
                    item["caption"],
                    "",
                    " · ".join(f"[{f.upper()}]({stem}.{f})" for f in self.formats),
                    "",
                ]
        lines += [
            "## LaTeX tables",
            "",
            "Use `\\input{...}` in a document with `booktabs` and `longtable`. Rates and units are in each caption; full precision inputs remain in `plot_data`.",
            "",
        ]
        for item in tables:
            lines += [
                f"- [{item['name']}](tables/{item['section']}/{item['name']}.tex): {item['caption']}"
            ]
        (self.root / "README.md").write_text("\n".join(lines) + "\n")
        preamble = textwrap.dedent(r"""\documentclass[9pt]{extarticle}
            \usepackage[paperwidth=8.5in,paperheight=11in,textwidth=6.642in,top=.65in,bottom=.65in]{geometry}
            \usepackage{fontspec}
            \setmainfont{DejaVu Sans}
            \setmonofont{DejaVu Sans Mono}
            \usepackage{booktabs,longtable,array,graphicx,caption,hyperref}
            \hypersetup{hidelinks}
            \setlength{\parindent}{0pt}
            \renewcommand{\arraystretch}{1.13}
            \begin{document}
            """)
        inputs = "\n\\clearpage\n".join(
            r"\input{tables/" + a["section"] + "/" + a["name"] + "}" for a in tables
        )
        (self.root / "tables.tex").write_text(preamble + inputs + "\n\\end{document}\n")
        include_lines = []
        for item in figures:
            if "pdf" in item["formats"]:
                environment = "figure" if item["width_inches"] < 4 else "figure*"
                width = r"\columnwidth" if environment == "figure" else r"\textwidth"
                include_lines.append(
                    r"\begin{"
                    + environment
                    + r"}[t]\centering"
                    + "\n"
                    + r"\includegraphics[width="
                    + width
                    + "]{"
                    + self.component
                    + "/"
                    + item["section"]
                    + "/"
                    + item["name"]
                    + ".pdf}\n"
                    + r"\caption{"
                    + tex_escape(item["caption"])
                    + "}\n"
                    + r"\label{fig:"
                    + self.component
                    + "-"
                    + item["name"].replace("_", "-")
                    + "}\n\\end{"
                    + environment
                    + "}\n"
                )
        (self.root / "figures.tex").write_text(
            "% Paths relative to plots_out; select the desired figures.\n"
            + "\n".join(include_lines)
        )
        extra = [
            self.root / name
            for name in (
                "figures.pdf",
                "tables.tex",
                "figures.tex",
                "README.md",
                "appendix/examples_verbatim.txt",
            )
        ]
        manifest["supplementary_hashes"] = {
            p.relative_to(self.root).as_posix(): sha256(p) for p in extra if p.exists()
        }
        write_json(self.root / "manifest.json", manifest)
        return manifest

    def _paths(self, artifact):
        if artifact["kind"] == "figure":
            stem = self.root / artifact["section"] / artifact["name"]
            return [
                stem.with_suffix("." + extension)
                for extension in [
                    *artifact["formats"],
                    "caption.txt",
                    *(["csv"] if artifact["data"] else []),
                ]
            ]
        stem = self.root / "tables" / artifact["section"] / artifact["name"]
        return [stem.with_suffix("." + extension) for extension in ("tex", "csv")]
