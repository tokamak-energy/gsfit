"""A picture of GSFit's settings open in XML Form Editor, for the README.

XML Form Editor (https://github.com/pfbuxton/xml-form-editor) is a VS Code extension which opens an XML file as a form, built from the file's XSD
schema. This draws it showing `GSFIT_code_settings.xml`, GSFit's default settings, as VS Code shows it, in VS Code's Dark+ and Light+ themes.
The README shows the light version, and the dark version when the reader opens it.

The form is not redrawn by hand. The extension is downloaded from the VS Code Marketplace and its webview, which is compiled to WebAssembly, is run in
a headless Chromium inside `harness.html`, which stands in for VS Code and the extension. The sections in `SECTIONS_TO_EXPAND` are expanded, as a user
would, and the form's markup, with the CSS rules which apply to it, is put inside an SVG `<foreignObject>`, below a copy of VS Code's tab and
breadcrumbs. So the picture is the extension as it is, sharp at any size, and small.

The SVG is drawn by the browser it is viewed in, in that system's fonts, as VS Code would be: Segoe UI on Windows and San Francisco on macOS.
The text is wider or narrower with the font, so the bottom of the picture, which fades out, falls on a different row.
The form's controls are drawn as boxes, and nothing in it is positioned, faded or rotated, as WebKit, Safari's engine, can misplace these inside an
SVG image (see `STATIC_CSS` in `harness.html`).

Usage: python xml_form_editor.py [--chromium PATH]
Needs Playwright (`uv pip install playwright`), and a Chromium: the one Playwright installs (`playwright install chromium`), otherwise one on the PATH.
Downloads the extension, VS Code's styles for webviews, and the themes' colours.
Writes `xml_form_editor_dark.svg` and `xml_form_editor_light.svg` into this script's directory.
"""

import argparse
import gzip
import io
import json
import os
import re
import shutil
import tempfile
import threading
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from functools import partial
from http.server import SimpleHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from playwright.sync_api import sync_playwright

# --- What is drawn ---
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_DIRECTORY = SCRIPT_DIRECTORY.parent.parent
# The settings file the form is opened on, relative to the repository
SETTINGS_FILE = "python/gsfit/settings/default/GSFIT_code_settings.xml"
# Sections which link to another file start collapsed. These are expanded, in turn, as a user would
SECTIONS_TO_EXPAND = ["equilibrium", "numerics"]


@dataclass
class Theme:
    """A VS Code theme, which the form is drawn in"""

    name: str  # as VS Code names it
    frame_color: str  # the colour of the picture's edge


# By the names webview-playground records them under, `dark` and `light`, which are also the kinds VS Code marks a webview's `<body>` with, as
# `vscode-dark` and `vscode-light`
THEMES: dict[str, Theme] = {
    "dark": Theme(name="Dark+", frame_color="#3f3f3f"),
    "light": Theme(name="Light+", frame_color="#d4d4d4"),
}

# The fonts VS Code gives a webview on Windows, macOS and Linux, in one list each, so that the picture is in the fonts VS Code would use on the system
# it is viewed on
FONT_VARIABLES: dict[str, str] = {
    "--vscode-font-family": '-apple-system, BlinkMacSystemFont, "Segoe WPC", "Segoe UI", system-ui, "Ubuntu", "Droid Sans", sans-serif',
    "--vscode-font-weight": "normal",
    "--vscode-font-size": "13px",
    "--vscode-editor-font-family": 'Consolas, Menlo, Monaco, "Droid Sans Mono", "DejaVu Sans Mono", monospace',
    "--vscode-editor-font-weight": "normal",
    "--vscode-editor-font-size": "14px",
}

# --- The picture ---
WIDTH = 800  # [pixel]
HEIGHT = 900  # [pixel]
CORNER_RADIUS = 8  # [pixel]
# The bottom of the picture fades to the editor's background, as the form carries on below it
FADE_HEIGHT = 72  # [pixel]
# VS Code's tab and breadcrumbs, above the form
TABS_HEIGHT = 35  # [pixel]
BREADCRUMBS_HEIGHT = 22  # [pixel]
# Rows which start lower down the form than this, as it is laid out on this system, are left out of the picture. A narrower font than this
# system's fits more of the form into the picture: Segoe UI fits about a third more than DejaVu Sans
KEEP_ROWS_ABOVE = 1.5 * (HEIGHT - TABS_HEIGHT - BREADCRUMBS_HEIGHT)  # [pixel]

# --- Where the extension, VS Code's styles for webviews, and the themes' colours come from ---
VSIX_URL = "https://marketplace.visualstudio.com/_apis/public/gallery/publishers/pfbuxton/vsextensions/xml-form-editor/latest/vspackage"
# VS Code's default styles for webviews, such as the colours of `code`, which it puts before a webview's own
VSCODE_WEBVIEW_INDEX_URL = "https://raw.githubusercontent.com/microsoft/vscode/1.150.0/src/vs/workbench/contrib/webview/browser/pre/index.html"
# The variables VS Code gives a webview for each theme, as the webview-playground project recorded them from VS Code
THEME_VARIABLES_URL = "https://raw.githubusercontent.com/vscode-elements/webview-playground/f9a6f90413d0cc535839fb92445b7a5eebc540d7/dist/themes/{theme}.js"

# --- VS Code's tab and breadcrumbs, above the form ---
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
# Seti's icon for XML files, which is VS Code's default
XML_ICON = (
    f'<svg xmlns="{SVG_NAMESPACE}" class="file-icon" viewBox="0 0 16 16">'
    '<circle cx="4.5" cy="11.5" r="1.6"/>'
    '<path d="M3 7.6a5.4 5.4 0 0 1 5.4 5.4M3 3.8a9.2 9.2 0 0 1 9.2 9.2" fill="none"/>'
    "</svg>"
)
CLOSE_ICON = f'<svg xmlns="{SVG_NAMESPACE}" class="close" viewBox="0 0 16 16"><path d="M4.5 4.5 11.5 11.5M11.5 4.5 4.5 11.5"/></svg>'
SEPARATOR_ICON = f'<svg xmlns="{SVG_NAMESPACE}" class="separator" viewBox="0 0 16 16"><path d="M6.5 4 10.5 8 6.5 12"/></svg>'
CHROME_CSS = f"""
.window {{
  width: {WIDTH}px;
  height: {HEIGHT}px;
  background: var(--vscode-editor-background);
  font-family: var(--vscode-font-family);
  font-size: 13px;
}}
.tabs {{
  display: flex;
  height: {TABS_HEIGHT}px;
  background: var(--vscode-editorGroupHeader-tabsBackground);
}}
.tab {{
  display: flex;
  align-items: center;
  box-sizing: border-box;
  height: {TABS_HEIGHT}px;
  padding: 0 8px 0 12px;
  border-right: 1px solid var(--vscode-tab-border);
  background: var(--vscode-tab-activeBackground);
  color: var(--vscode-tab-activeForeground);
  white-space: nowrap;
}}
.file-icon {{
  flex: none;
  width: 16px;
  height: 16px;
  margin-right: 6px;
  fill: #e37933;
  stroke: #e37933;
  stroke-width: 1.8;
}}
.close {{
  width: 16px;
  height: 16px;
  margin-left: 12px;
  fill: none;
  stroke: var(--vscode-icon-foreground);
  stroke-width: 1.2;
  stroke-linecap: round;
}}
.breadcrumbs {{
  display: flex;
  align-items: center;
  height: {BREADCRUMBS_HEIGHT}px;
  padding-left: 12px;
  background: var(--vscode-breadcrumb-background);
  color: var(--vscode-breadcrumb-foreground);
  white-space: nowrap;
}}
.separator {{
  width: 16px;
  height: 16px;
  margin: 0 3px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.2;
  stroke-linecap: round;
  stroke-linejoin: round;
}}
"""


class RequestHandler(SimpleHTTPRequestHandler):
    """Serves `harness.html`, with what it loads, from its directory, and the repository under `/gsfit/`, which the settings are read from"""

    def guess_type(self, path: str | os.PathLike[str]) -> str:
        # Set here, as a system's own types can be wrong: on Windows `.js` can be `text/plain`, which a browser won't run as a module
        if str(path).endswith(".js"):
            return "text/javascript"
        if str(path).endswith(".wasm"):
            return "application/wasm"
        return super().guess_type(path)

    def translate_path(self, path: str) -> str:
        url_path: str = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
        if not url_path.startswith("/gsfit/"):
            return super().translate_path(path)
        file_path: Path = (REPOSITORY_DIRECTORY / url_path.removeprefix("/gsfit/")).resolve()
        if not file_path.is_relative_to(REPOSITORY_DIRECTORY):
            # Not found, rather than a file outside the repository
            return str(Path(self.directory) / "not_in_the_repository")
        return str(file_path)

    def log_message(self, format: str, *args: Any) -> None:
        """The requests are not reported"""


def download(url: str) -> bytes:
    """
    :param url: The file's URL
    :return: The file, unzipped if it was sent gzipped, as the Marketplace sends extensions
    """
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "gsfit"}), timeout=60) as response:
        content: bytes = response.read()
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    return content


def draw_svg(form: dict[str, str], theme: Theme, variables: dict[str, str], extension_version: str) -> str:
    """
    :param form: The static copy of the form, from `collect()` in `harness.html`: its `xhtml`, and the `css` which applies to it
    :param theme: The theme the form is drawn in
    :param variables: The theme's variables, as VS Code gives them to a webview
    :param extension_version: The version of XML Form Editor the form is drawn from
    :return: The SVG
    """
    css: str = CHROME_CSS + form["css"]
    # Only the variables which the CSS uses. Those it uses which the theme leaves out take the fallbacks in the CSS, as they do in VS Code
    names: set[str] = set(re.findall("var\\((--vscode-[\\w-]+)", css))
    declarations: str = ""
    for name in sorted(names):
        if name in variables:
            declarations += f"\n  {name}: {variables[name]};"
    css = f".window {{{declarations}\n}}\n{css}"

    settings_path: Path = Path(SETTINGS_FILE)
    breadcrumbs: str = ""
    for folder in settings_path.parent.parts:
        breadcrumbs += f"<span>{folder}</span>{SEPARATOR_ICON}"
    chrome: str = (
        f'<div class="tabs"><div class="tab">{XML_ICON}<span>{settings_path.name}</span>{CLOSE_ICON}</div></div>'
        f'<div class="breadcrumbs">{breadcrumbs}{XML_ICON}<span>{settings_path.name}</span></div>'
    )
    # The form's namespace is declared by the window it is put in
    webview: str = form["xhtml"].replace(' xmlns="http://www.w3.org/1999/xhtml"', "", 1)
    background: str = variables["--vscode-editor-background"]
    return f"""<svg xmlns="{SVG_NAMESPACE}" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<!-- Drawn by xml_form_editor.py, beside this file: XML Form Editor {extension_version} (https://github.com/pfbuxton/xml-form-editor) showing {SETTINGS_FILE} in VS Code's {theme.name} theme -->
<title>GSFit's settings in XML Form Editor</title>
<defs>
<clipPath id="window"><rect width="{WIDTH}" height="{HEIGHT}" rx="{CORNER_RADIUS}"/></clipPath>
<linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{background}" stop-opacity="0"/><stop offset="1" stop-color="{background}"/></linearGradient>
</defs>
<g clip-path="url(#window)">
<foreignObject width="{WIDTH}" height="{HEIGHT}">
<div xmlns="http://www.w3.org/1999/xhtml" class="window">
<style><![CDATA[
{css}
]]></style>
{chrome}
{webview}
</div>
</foreignObject>
<rect y="{HEIGHT - FADE_HEIGHT}" width="{WIDTH}" height="{FADE_HEIGHT}" fill="url(#fade)"/>
</g>
<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{HEIGHT - 1}" rx="{CORNER_RADIUS - 0.5}" fill="none" stroke="{theme.frame_color}"/>
</svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Draws GSFit's settings open in XML Form Editor, for the README")
    parser.add_argument("--chromium", type=Path, help="The Chromium to draw with; by default Playwright's, if it is installed, otherwise one on the PATH")
    arguments: argparse.Namespace = parser.parse_args()

    with tempfile.TemporaryDirectory() as temporary_directory:
        site_directory: Path = Path(temporary_directory)
        shutil.copy(SCRIPT_DIRECTORY / "harness.html", site_directory / "harness.html")

        # The extension: only its webview and the webview's CSS are needed
        vsix: zipfile.ZipFile = zipfile.ZipFile(io.BytesIO(download(VSIX_URL)))
        extension_version: str = json.loads(vsix.read("extension/package.json"))["version"]
        for vsix_name in vsix.namelist():
            if vsix_name.startswith("extension/dist/webview/") or vsix_name == "extension/media/webview.css":
                site_path: Path = site_directory / vsix_name.removeprefix("extension/")
                site_path.parent.mkdir(parents=True, exist_ok=True)
                site_path.write_bytes(vsix.read(vsix_name))

        # VS Code's default styles for webviews, which its `index.html` holds as a string
        index_html: str = download(VSCODE_WEBVIEW_INDEX_URL).decode()
        styles_start: int = index_html.index("@layer vscode-default {")
        styles_end: int = index_html.index("}`;", styles_start) + 1
        (site_directory / "vscode-default.css").write_text(index_html[styles_start:styles_end], encoding="utf-8")

        # Each theme's variables. webview-playground lists them as `export const theme = [["--vscode-...", "..."], ...];`, whose list is JSON but for
        # its trailing comma, and the `\.` it writes for a `.` in a name, such as `--vscode-checkbox-disabled.background`
        theme_variables: dict[str, dict[str, str]] = {}
        (site_directory / "themes").mkdir()
        for theme_key in THEMES:
            source: str = download(THEME_VARIABLES_URL.format(theme=theme_key)).decode()
            list_text: str = source[source.index("[", source.index("export const theme")) : source.rindex("]") + 1]
            pairs: list[list[str]] = json.loads(re.sub(",\\s*\\]", "]", list_text.replace("\\.", ".")))
            variables: dict[str, str] = {}
            for variable_name, variable_value in pairs:
                variables[variable_name] = variable_value
            variables.update(FONT_VARIABLES)
            theme_variables[theme_key] = variables
            (site_directory / "themes" / f"{theme_key}.json").write_text(json.dumps(variables), encoding="utf-8")

        server: ThreadingHTTPServer = ThreadingHTTPServer(("127.0.0.1", 0), partial(RequestHandler, directory=str(site_directory)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        harness_url: str = f"http://127.0.0.1:{server.server_port}/harness.html?file=/gsfit/{SETTINGS_FILE}"

        with sync_playwright() as playwright:
            executable_path: str | None = None
            if arguments.chromium is not None:
                executable_path = str(arguments.chromium)
            elif not Path(playwright.chromium.executable_path).exists():
                for executable_name in ["chromium-browser", "chromium", "google-chrome"]:
                    executable_path = shutil.which(executable_name)
                    if executable_path is not None:
                        break
            browser = playwright.chromium.launch(executable_path=executable_path)
            for theme_key, theme in THEMES.items():
                page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
                page.goto(f"{harness_url}&theme={theme_key}")
                page.wait_for_selector(".row.section")
                page.wait_for_load_state("networkidle")
                for section_name in SECTIONS_TO_EXPAND:
                    name_pattern: re.Pattern[str] = re.compile("^" + re.escape(section_name) + "$")
                    section = page.locator(".row.section").filter(has=page.locator(".title > .name", has_text=name_pattern)).first
                    if "open" not in (section.locator(".title > .twisty").get_attribute("class") or ""):
                        section.locator(".title > .twisty").click()
                    section.locator(".title > .twisty.open").wait_for()
                # Time for the files the expanded sections link to to be read, and shown
                page.wait_for_timeout(1000)
                form: dict[str, str] = page.evaluate("keepRowsAbove => collect(keepRowsAbove)", KEEP_ROWS_ABOVE)
                page.close()

                svg_path: Path = SCRIPT_DIRECTORY / f"xml_form_editor_{theme_key}.svg"
                svg_path.write_text(draw_svg(form, theme, theme_variables[theme_key], extension_version), encoding="utf-8")
                print(f"saved {svg_path}")
            browser.close()
        server.shutdown()


if __name__ == "__main__":
    main()
