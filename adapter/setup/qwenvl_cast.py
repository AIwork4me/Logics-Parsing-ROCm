"""Extracted from alibaba/Logics-Parsing inference_v2.py — Apache 2.0."""
from __future__ import annotations
import re as _re


def _remove_lines_starting_with(text: str) -> str:
    lines = text.splitlines(keepends=True)
    filtered = []
    prefixes_to_remove = ('Z:',)
    for line in lines:
        stripped = line.lstrip()
        if not stripped.strip():
            continue
        if stripped.startswith(prefixes_to_remove):
            continue
        filtered.append(line)
    return "".join(filtered)


def _process_code_content(content: str) -> str:
    content = content.replace('```', '')
    content = _re.sub(r'^\s*<pre[^>]*>', '', content, flags=_re.IGNORECASE)
    content = _re.sub(r'</pre>\s*$', '', content, flags=_re.IGNORECASE)
    content = _re.sub(r'^\s*<code[^>]*>', '', content, flags=_re.IGNORECASE)
    content = _re.sub(r'</code>\s*$', '', content, flags=_re.IGNORECASE)
    return f"```code\n{content.strip()}\n```"


def _process_pseudocode_content(content: str) -> str:
    content = content.replace('```', '')
    content = _re.sub(r'^\s*<(pre|code)[^>]*>', '', content, flags=_re.IGNORECASE | _re.MULTILINE)
    content = _re.sub(r'</(pre|code)>\s*$', '', content, flags=_re.IGNORECASE | _re.MULTILINE)

    math_blocks = []
    def save_math(match):
        placeholder = f"___MATH_ID_{len(math_blocks)}___"
        math_blocks.append(match.group(0))
        return placeholder

    math_pattern = r'(\$\$.*?\$\$|\$.*?\$)'
    protected_content = _re.sub(math_pattern, save_math, content, flags=_re.DOTALL)

    protected_content = protected_content.replace(' ', '&nbsp;')
    protected_content = protected_content.replace('\t', '&nbsp;&nbsp;&nbsp;&nbsp;')
    protected_content = protected_content.replace('\n', '<br>')

    final_content = protected_content
    for i, original_math in enumerate(math_blocks):
        placeholder = f"___MATH_ID_{i}___"
        final_content = final_content.replace(placeholder, original_math)

    return f"___\n<br>{final_content.strip()}<br>\n___"


def qwenvl_cast_html_tag(input_text: str) -> str:
    output = input_text
    IMG_RE = _re.compile(
        r'<img\b[^>]*\bdata-bbox\s*=\s*"?\d+,\d+,\d+,\d+"?[^>]*\/?>',
        flags=_re.IGNORECASE,
    )
    output = IMG_RE.sub('', output)

    def replace_code(match):
        content = match.group(1)
        processed_content = _process_code_content(content)
        return f"\n\n{processed_content}\n\n"

    code_pattern = _re.compile(
        r'<div\b[^>]*class="code"[^>]*>(.*?)</div>',
        flags=_re.DOTALL | _re.IGNORECASE,
    )
    output = code_pattern.sub(replace_code, output)

    def replace_pseudocode(match):
        content = match.group(1)
        processed_content = _process_pseudocode_content(content)
        return f"\n\n{processed_content}\n\n"

    pseudocode_pattern = _re.compile(
        r'<div\b[^>]*class="pseudocode"[^>]*>(.*?)</div>',
        flags=_re.DOTALL | _re.IGNORECASE,
    )
    output = pseudocode_pattern.sub(replace_pseudocode, output)

    def strip_div(class_name: str, txt: str) -> str:
        if class_name in ['code', 'pseudocode']:
            return txt

        def replace_func(match):
            content = match.group(1)
            if class_name == 'chart':
                content = _re.sub(r'^\s*(click\s+|style\s+|linkStyle\s+|stroke|classDef\s+|class\s+)\b.*\n?', '', content, flags=_re.MULTILINE | _re.IGNORECASE)
                content = _re.sub(r'^\s*(?:%%|::icon).*\n?', '', content, flags=_re.MULTILINE)
                content = content.strip()
                if content.startswith('mermaid'):
                    content = '```' + content
                elif _re.match(r'^```\s*mermaid', content):
                    pass
                else:
                    content = '```mermaid\n' + content
                if not content.endswith('```'):
                    content += '\n```'

            if class_name == 'music':
                content = _remove_lines_starting_with(content)
                content = content.strip()
                if content.startswith('abc'):
                    content = '```' + content
                elif _re.match(r'^```\s*abc', content):
                    pass
                else:
                    content = '```abc\n' + content
                if not content.endswith('```'):
                    content += '\n```'

            return f"\n\n{content}\n\n"

        pattern = _re.compile(
            rf'\s*<div\b[^>]*class="{class_name}"[^>]*>(.*?)</div>\s*',
            flags=_re.DOTALL | _re.IGNORECASE,
        )
        return pattern.sub(replace_func, txt)

    other_classes = ['image', 'chemistry', 'table', 'formula', 'image caption', 'table caption']
    for cls in other_classes:
        output = strip_div(cls, output)

    output = _re.sub(
        r'<p\b[^>]*>(.*?)</p>',
        r'\n\n\1\n\n',
        output,
        flags=_re.DOTALL | _re.IGNORECASE,
    )

    output = output.replace(" </td>", "</td>")
    return output
