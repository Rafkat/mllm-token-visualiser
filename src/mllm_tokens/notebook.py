"""Rich display in Jupyter and other notebooks.

Reports that have an HTML page define ``_repr_html_``, so a report as the
last expression of a cell shows the same page as ``to_html()``. The page goes
in an ``iframe`` (``srcdoc``) so its styles and scripts do not touch the
notebook's. The frame grows to the page's height once it loads, where the
notebook lets its outputs run scripts; otherwise it keeps ``height``.
"""

import html

DEFAULT_HEIGHT = 720

_FIT_HEIGHT = (
    "try{var d=this.contentWindow.document.documentElement;"
    "this.style.height=(d.scrollHeight+4)+'px'}catch(e){}"
)


def iframe(page: str, *, height: int = DEFAULT_HEIGHT) -> str:
    """Wrap a full HTML page for a notebook output cell."""
    return (
        f'<iframe srcdoc="{html.escape(page, quote=True)}" '
        f'style="width:100%;height:{height}px;border:0" '
        f'onload="{html.escape(_FIT_HEIGHT, quote=True)}" '
        'title="mllm-tokens report"></iframe>'
    )
