"""Tiny, safe markdown renderer for LLM answers (bold, inline code, bullet/numbered lists)."""

import re

from django import template
from django.utils.html import escape
from django.utils.safestring import mark_safe

register = template.Library()

_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")


def _inline(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


@register.filter
def simple_md(value: str):
    lines = escape(value or "").splitlines()
    out, in_list, para = [], False, []

    def flush_para():
        if para:
            out.append("<p>" + "<br>".join(_inline(x) for x in para) + "</p>")
            para.clear()

    for line in lines:
        m = _BULLET.match(line)
        if m:
            flush_para()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(m.group(1))}</li>")
        elif not line.strip():
            flush_para()
            if in_list:
                out.append("</ul>")
                in_list = False
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            para.append(re.sub(r"^#+\s*", "", line))
    flush_para()
    if in_list:
        out.append("</ul>")
    return mark_safe("".join(out))
