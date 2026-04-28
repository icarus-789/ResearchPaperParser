import os
import io
import base64
import threading
import time
import re
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import pymupdf  # PyMuPDF — no Poppler needed
from PIL import Image
import requests

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 MB max upload
app.config['UPLOAD_FOLDER'] = './uploads'

progress_state = {
    'status': 'idle',
    'current_page': 0,
    'total_pages': 0,
    'current_strip': 0,
    'total_strips': 0,
    'message': '',
    'progress_percent': 0,
    'error': None,
    'running_summary': '',
    'preview_lines': [],
    'current_stream': '',
    'output_path': ''
}
progress_lock = threading.Lock()


def update_progress(**kwargs):
    with progress_lock:
        progress_state.update(kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Image helpers
# ─────────────────────────────────────────────────────────────────────────────

def encode_image_to_base64(image):
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=95)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def split_image_into_strips(image, num_strips, overlap_percent=5):
    """Horizontally split image into `num_strips` overlapping strips."""
    width, height = image.size
    strip_height = height // num_strips
    # overlap_percent applies to strip height
    overlap_px = int(strip_height * overlap_percent / 100)

    strips = []
    for i in range(num_strips):
        top = max(0, i * strip_height - overlap_px)
        bottom = min(height, (i + 1) * strip_height + overlap_px)
        strips.append(image.crop((0, top, width, bottom)))
    return strips


# ─────────────────────────────────────────────────────────────────────────────
# LM Studio API client (retry + thinking-token stripping)
# ─────────────────────────────────────────────────────────────────────────────

def strip_thinking_tokens(text):
    # Strip properly closed thinking blocks
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<thought>.*?</thought>', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'```thought\s*.*?```', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'reasoning_content\s*[:=].*?(\n|$)', '', text, flags=re.IGNORECASE)
    
    # Strip unclosed thinking blocks in case the model's stream was cut off (e.g. hit max_tokens)
    text = re.sub(r'<think>(?!.*</think>).*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r'<thought>(?!.*</thought>).*$', '', text, flags=re.DOTALL | re.IGNORECASE)
    
    return text.strip()


# Matches system-prompt section headers that the model sometimes echoes verbatim
_ECHOED_SECTION_RE = re.compile(
    r'(?:^|\n)'
    r'('
    r'(?:DOCUMENT CONTEXT|PREVIOUS (?:DOCUMENT )?SUMMARY|PAGE INFO|ANTI-HALLUCINATION'
    r'|TRANSCRIPTION RULES|OUTPUT FORMATTING RULES'
    r')\s*[\(\[]?[^:\n]{0,30}[\)\]]?\s*:'
    r')'
    r'.*?'
    r'(?=\n#{1,3} |\n\*\*|\Z)',
    re.IGNORECASE | re.DOTALL,
)

# Shorter patterns for single-line echoes
_ECHOED_LINE_RE = re.compile(
    r'^(?:DOCUMENT CONTEXT|PREVIOUS (?:DOCUMENT )?SUMMARY|PAGE INFO|'
    r'ANTI-HALLUCINATION|TRANSCRIPTION RULES|OUTPUT FORMATTING RULES'
    r'|CONTINUITY|VERBATIM TEXT|EQUATIONS|FIGURES & IMAGES|FLOWCHARTS'
    r'|BOILERPLATE MARKING|TABLES)'
    r'\s*[:\-—].*$',
    re.IGNORECASE | re.MULTILINE,
)


def strip_injected_context(text, running_summary=''):
    """Remove system-prompt sections the model accidentally echoes into its output."""
    # Remove the internal context fence if the model repeats it
    text = re.sub(
        r'<<<INTERNAL CONTEXT.*?>>>.*?<<<END INTERNAL CONTEXT>>>',
        '',
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    # Remove block echoes (e.g. "DOCUMENT CONTEXT: …" followed by multi-line content)
    text = _ECHOED_SECTION_RE.sub('', text)

    # Remove single-line rule echoes
    text = _ECHOED_LINE_RE.sub('', text)

    # If a substantial chunk of the running summary appears verbatim, strip it
    if running_summary:
        summary_lines = [l.strip() for l in running_summary.strip().split('\n') if l.strip()]
        # Use first 4 non-empty lines as a fingerprint
        fingerprint_lines = summary_lines[:4]
        if len(fingerprint_lines) >= 2:
            fingerprint = '\n'.join(fingerprint_lines)
            idx = text.find(fingerprint)
            if idx != -1:
                # Remove from that point to the next Markdown heading or end
                after = text[idx:]
                next_section = re.search(r'\n#{1,3} ', after)
                text = text[:idx] + (after[next_section.start():] if next_section else '')

    return re.sub(r'\n{3,}', '\n\n', text).strip()


def call_lm_studio_with_retry(url, model_id, messages, max_retries=3, timeout=300, stream_callback=None):
    headers = {'Content-Type': 'application/json'}
    payload = {
        'model': model_id,
        'messages': messages,
        'max_tokens': -1,  # Unlimited to prevent cutting off reasoning models
        'temperature': 0.1,
    }

    if stream_callback:
        payload['stream'] = True

    for attempt in range(max_retries):
        try:
            if stream_callback:
                resp = requests.post(
                    f"{url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                    stream=True
                )
                resp.raise_for_status()
                full_text = ""
                full_reasoning = ""
                for line in resp.iter_lines():
                    if line:
                        line_str = line.decode('utf-8').strip()
                        if line_str.startswith('data:'):
                            data_str = line_str[5:].strip()
                            if data_str == '[DONE]':
                                continue  # Do not break. Let the socket close naturally.
                            if not data_str:
                                continue
                            try:
                                chunk = json.loads(data_str)
                                choices = chunk.get('choices', [])
                                if choices:
                                    delta = choices[0].get('delta', {})
                                    
                                    # Some reasoning models send thoughts in a separate field
                                    content = delta.get('content') or ''
                                    reasoning = delta.get('reasoning_content') or ''
                                    
                                    if reasoning:
                                        full_reasoning += reasoning
                                    if content:
                                        full_text += content
                                        
                                    if reasoning or content:
                                        display_text = ""
                                        if full_reasoning:
                                            display_text += f"<think>\n{full_reasoning}\n</think>\n\n"
                                        if full_text:
                                            display_text += full_text
                                        
                                        stream_callback(display_text)
                                        
                            except Exception as e:
                                pass
                
                res = strip_thinking_tokens(full_text)
                if not res:
                    raise ValueError("Model returned empty content (possibly hit max tokens).")
                return res
            else:
                resp = requests.post(
                    f"{url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout,
                )
                resp.raise_for_status()
                data = resp.json()
                content = data['choices'][0]['message'].get('content', '') or ''
                res = strip_thinking_tokens(content)
                if not res:
                    raise ValueError("Model returned empty content.")
                return res

        except (requests.exceptions.RequestException, KeyError, IndexError, ValueError) as e:
            if attempt == max_retries - 1:
                print(f"LM Studio error after {max_retries} retries: {e}")
                return None
            time.sleep(2 ** attempt)  # exponential backoff: 1 s, 2 s, 4 s

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Cleaning pipeline (spec §7)
# ─────────────────────────────────────────────────────────────────────────────

def strip_boilerplate_markers(text):
    """Step 2: Remove [[[BOILERPLATE]]]…[[[END_BOILERPLATE]]] blocks inclusive."""
    return re.sub(
        r'\[\[\[BOILERPLATE\]\]\].*?\[\[\[END_BOILERPLATE\]\]\]',
        '',
        text,
        flags=re.DOTALL,
    ).strip()


# Step 3: rule-based patterns (case-insensitive, multi-language aware)
_BOILERPLATE_PATTERNS = [
    r'^\s*(page|pág|pagina|página|seite)\s*\d+\s*(of|de|/|von)\s*\d+\s*$',
    r'^\s*-?\s*\d+\s*-?\s*$',                              # standalone page number
    r'©.*?(all rights reserved|todos los derechos)',
    r'©\s*\d{4}\s*(IEEE|ACM|Springer|Elsevier|Nature)',    # ©2020 IEEE
    r'(?i)Authorized licensed use limited to:',            # IEEE Xplore download text
    r'(?i)Downloaded on.*?from IEEE Xplore',
    r'^\s*\d{3}-\d-\d{4}-\d{4}-\d/\d{2}/\$',               # ISBN/DOI prefixes like 978-1-7281-6286-7/20/$31.00
    r'(?i)IEEE International Conference on',               # IEEE Conference header
    r'^\s*doi:\s*10\.\d+',
    r'^\s*https?://\S+',
    r'^\s*received\s*:',
    r'^\s*accepted\s*:',
    r'^\s*published\s*:',
    r'^\s*copyright\b',
]
_BOILERPLATE_REGEXES = [re.compile(p, re.IGNORECASE) for p in _BOILERPLATE_PATTERNS]

def _is_boilerplate_line(line, repeated_lines_cache, page_idx):
    stripped = line.strip()
    if not stripped:
        return False  # Keep empty lines to preserve paragraph formatting and newlines

    for regex in _BOILERPLATE_REGEXES:
        if regex.search(stripped):
            return True

    # Step 4: repeated-line cache — remove if seen on at least one different page
    # Increased the threshold to 150 chars to catch longer repeating footers/headers
    # but not too long to drop whole paragraphs.
    if len(stripped) < 150:
        pages_seen = repeated_lines_cache.get(stripped, set())
        if pages_seen and page_idx not in pages_seen:
            return True

    return False


def clean_response_text(raw_text, repeated_lines_cache, page_idx):
    """Steps 3 + 4: rule-based removal and repeated-line filtering.

    Does NOT update the cache; call update_repeated_lines_cache() after the
    full page is done.
    """
    return '\n'.join(
        line for line in raw_text.split('\n')
        if not _is_boilerplate_line(line, repeated_lines_cache, page_idx)
    ).strip()


def update_repeated_lines_cache(text, cache, page_idx):
    """After a page is fully cleaned, record its lines in the per-page cache."""
    for line in text.split('\n'):
        stripped = line.strip()
        if stripped:
            cache.setdefault(stripped, set()).add(page_idx)


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing corrections (spec §8)
# ─────────────────────────────────────────────────────────────────────────────

# Matches LaTeX-like tokens that lack $ delimiters
_LATEX_TOKEN_RE = re.compile(
    r'(?<!\$)'
    r'('
    r'\\[a-zA-Z]+\b'                      # \alpha, \sum, \frac …
    r'|[a-zA-Z0-9]+_\{[^}]+\}'            # x_{ij}
    r'|[a-zA-Z0-9]+\^\{[^}]+\}'           # x^{2}
    r'|[a-zA-Z][_\^][a-zA-Z0-9]'          # x_i, x^2 (simple)
    r')'
    r'(?!\$)'
)


def fix_math_formatting(text):
    """If text has no $ delimiters but contains LaTeX-like tokens, wrap them."""
    if '$' in text:
        return text  # already has math delimiters

    # Split on code fences to leave code blocks untouched
    parts = re.split(r'(```[\s\S]*?```)', text)
    result = []
    for part in parts:
        if part.startswith('```'):
            result.append(part)
        else:
            result.append(_LATEX_TOKEN_RE.sub(r'$\1$', part))
    return ''.join(result)


def fix_mermaid_fencing(text):
    """Wrap bare flowchart/graph lines in a ```mermaid fence if not already fenced."""
    lines = text.split('\n')
    result = []
    in_fence = False
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith('```'):
            in_fence = not in_fence
            result.append(line)
            i += 1
            continue

        if not in_fence and re.match(r'^(flowchart|graph)\s', stripped, re.IGNORECASE):
            # Collect the diagram block until an empty line or a new heading
            diagram = []
            while i < len(lines):
                l = lines[i]
                if not l.strip() and diagram:
                    break
                if l.strip().startswith('#') and diagram:
                    break
                diagram.append(l)
                i += 1
            result.append('```mermaid')
            result.extend(diagram)
            result.append('```')
            continue

        result.append(line)
        i += 1

    return '\n'.join(result)


# Matches a [Figure …] block: header line, Caption line, Description line (first)
_FIGURE_BLOCK_RE = re.compile(
    r'(\[Figure[^\]]*\]\s*\nCaption:[^\n]*\nDescription:)([ \t]*[^\n]*)',
    re.IGNORECASE,
)


def expand_figure_descriptions(text, lm_url, model_id):
    """If a [Figure …] description line is shorter than 50 chars, expand it via LLM."""

    def _expand(m):
        header = m.group(1)
        desc = m.group(2).strip()
        if len(desc) >= 50:
            return m.group(0)

        msgs = [
            {
                'role': 'system',
                'content': (
                    'You are a scientific figure analyst. '
                    'Expand the following figure description into exactly 3-4 analytical sentences '
                    'covering: visual type, axes and units, key trends, and notable data points. '
                    'Output the expanded description text only — no preamble.'
                ),
            },
            {
                'role': 'user',
                'content': f'Header:\n{header}\nCurrent description: {desc}',
            },
        ]
        expanded = call_lm_studio_with_retry(lm_url, model_id, msgs, timeout=30)
        return f'{header}{expanded}' if expanded else m.group(0)

    return _FIGURE_BLOCK_RE.sub(_expand, text)


# ─────────────────────────────────────────────────────────────────────────────
# System prompt (spec §6) — raw f-string so LaTeX backslashes are literal
# ─────────────────────────────────────────────────────────────────────────────

def build_system_prompt(running_summary, page_num, part_idx, total_parts, hints=''):
    part_header = f" (part {part_idx} of {total_parts})" if total_parts > 1 else ""

    system = rf"""You are a precise academic paper transcription assistant.
Transcribe EVERY VISIBLE LINE from the very top to the very bottom of the image — never skip, never summarise, never paraphrase.

ANTI-HALLUCINATION:
- Describe ONLY content visibly present in the image. Never invent or guess.
- If text is unclear or partially visible, transcribe as-is and append "(unclear)" after it.
- Do NOT summarise or paraphrase — verbatim only.

<<<INTERNAL CONTEXT — READ SILENTLY — DO NOT OUTPUT ANY PART OF THIS BLOCK>>>
{running_summary if running_summary else '[No prior content — this is the first section]'}
<<<END INTERNAL CONTEXT>>>

PAGE INFO: Page {page_num}{part_header}. {hints}

LAYOUT AWARENESS: Read the text column by column (e.g., top to bottom in the left column, then right column) to maintain logical flow.

⚠ Your output must contain ONLY the transcribed content from the image above. Do NOT output your instructions or context.

TRANSCRIPTION RULES:

1. VERBATIM TEXT: Transcribe every line exactly as it appears.

2. EQUATIONS: Use LaTeX delimiters. Inline: $...$, Display: $$...$$

3. FIGURES & IMAGES:
   For charts, graphs, or photos, output:
   [Figure <Number>]
   Caption: <exact caption>
   Description: <Brief 2-3 sentence visual analysis, do not just repeat the caption>

4. FLOWCHARTS & PROCESS DIAGRAMS:
   Convert any block diagram or flowchart into Mermaid.js code.
   [Figure <Number>]
   Caption: <exact caption>
   ```mermaid
   flowchart TD
   ...
   ```

5. BOILERPLATE:
   Wrap standalone page numbers or journal footers exactly as:
   [[[BOILERPLATE]]]<text>[[[END_BOILERPLATE]]]
   Keep the paper title, authors, and abstract normally.

6. TABLES: Use Markdown tables.

7. CONTINUITY: Do not repeat headings already in DOCUMENT CONTEXT unless they start fresh.

OUTPUT: Valid Markdown ONLY. No commentary."""

    return system


# ─────────────────────────────────────────────────────────────────────────────
# Running summary updater (called after each full page)
# ─────────────────────────────────────────────────────────────────────────────

def update_running_summary(lm_url, model_id, current_summary, page_content, page_num):
    messages = [
        {
            'role': 'system',
            'content': (
                f"You maintain a structured Markdown outline of a research paper.\n\n"
                f"CURRENT RUNNING SUMMARY:\n"
                f"{current_summary if current_summary else '[Empty]'}\n\n"
                f"NEW PAGE CONTENT:\n"
                f"{page_content}\n\n"
                "INSTRUCTIONS:\n"
                "1. Merge new content into the summary.\n"
                "2. Note the layout (e.g. 'Layout: Two-column').\n"
                "3. Use standard Markdown headings.\n"
                "4. Output ONLY the updated summary in valid Markdown. No preamble."
            ),
        },
        {'role': 'user', 'content': 'Update the running summary.'},
    ]
    updated = call_lm_studio_with_retry(lm_url, model_id, messages, timeout=30)
    return updated if updated else current_summary


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline (background thread)
# ─────────────────────────────────────────────────────────────────────────────

def process_paper(
    pdf_path, lm_url, model_id, working_dir, output_path,
    enable_split=True, num_strips=3, overlap_percent=5,
    per_page_split_enabled=False, per_page_splits=None,
):
    try:
        update_progress(status='processing', message='Initializing PDF conversion…')

        os.makedirs(working_dir, exist_ok=True)
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

        with open(pdf_path, 'rb') as f:
            pdf_bytes = f.read()

        update_progress(message='Rendering PDF pages at 200 DPI…')
        doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=200, colorspace=pymupdf.csRGB)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        doc.close()

        total_pages = len(images)
        update_progress(total_pages=total_pages, current_page=0)

        # Maps line_text -> set[page_idx] — tracks verbatim lines across pages
        repeated_lines_cache: dict[str, set[int]] = {}

        # Create output file with document header
        with open(output_path, 'w', encoding='utf-8') as f_out:
            f_out.write(f"# Parsed Paper: {os.path.basename(pdf_path)}\n\n")
            f_out.write("**Generated by Document Parser**  \n")
            f_out.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f_out.write(f"LM Studio Model: {model_id}\n")
            f_out.write("---\n\n")
            f_out.flush()

        running_summary = ''

        for page_idx, page_image in enumerate(images, 1):
            update_progress(
                current_page=page_idx,
                message=f'Processing page {page_idx}/{total_pages}…',
                progress_percent=int((page_idx - 1) / total_pages * 100),
            )

            # Save full-page reference image
            page_image.save(
                os.path.join(working_dir, f'page_{page_idx:04d}.jpg'),
                'JPEG', quality=95,
            )

            # Determine strip configuration for this page
            if enable_split:
                if per_page_split_enabled and per_page_splits:
                    idx = min(page_idx - 1, len(per_page_splits) - 1)
                    strips_count = per_page_splits[idx]
                else:
                    strips_count = num_strips
                strips = split_image_into_strips(page_image, strips_count, overlap_percent)
            else:
                strips = [page_image]
            total_strips = len(strips)

            update_progress(total_strips=total_strips, current_strip=0)

            page_cleaned_parts: list[str] = []
            last_heading: str | None = None
            strip_hints: list[str] = []

            # Write page marker immediately so the file is always valid
            with open(output_path, 'a', encoding='utf-8') as f_out:
                f_out.write(f'\n## Page {page_idx}\n\n')
                f_out.flush()

            for strip_idx, strip_img in enumerate(strips, 1):
                img_b64 = encode_image_to_base64(strip_img)

                # Continuity hints for the model
                hints = ''
                if strip_idx > 1 and strip_hints:
                    hints = f"Previous part(s) on this page covered: {'; '.join(strip_hints[-2:])}"
                elif page_idx > 1 and page_cleaned_parts:
                    tail = '\n'.join(
                        l for l in page_cleaned_parts[-1].split('\n') if l.strip()
                    )[-3:]
                    if tail:
                        hints = f"Previous page ended with: {tail[:200]}"

                system_prompt = build_system_prompt(
                    running_summary=running_summary,
                    page_num=page_idx,
                    part_idx=strip_idx,
                    total_parts=total_strips,
                    hints=hints,
                )

                if total_strips > 1:
                    user_text = f'Page {page_idx}, part {strip_idx} of {total_strips}. Transcribe every visible line from top to bottom.'
                    progress_msg = f'Page {page_idx}/{total_pages} — part {strip_idx}/{total_strips}'
                else:
                    user_text = f'Page {page_idx}. Transcribe every visible line from top to bottom.'
                    progress_msg = f'Page {page_idx}/{total_pages}'

                update_progress(
                    current_strip=strip_idx,
                    message=progress_msg,
                )

                messages = [
                    {'role': 'system', 'content': system_prompt},
                    {
                        'role': 'user',
                        'content': [
                            {
                                'type': 'image_url',
                                'image_url': {'url': f'data:image/jpeg;base64,{img_b64}'},
                            },
                            {
                                'type': 'text',
                                'text': user_text,
                            },
                        ],
                    },
                ]

                raw_response = None
                while raw_response is None:
                    with progress_lock:
                        progress_state['current_stream'] = ''

                    def handle_stream(text):
                        with progress_lock:
                            progress_state['current_stream'] = text

                    raw_response = call_lm_studio_with_retry(lm_url, model_id, messages, stream_callback=handle_stream)
                    if raw_response is None:
                        fail_msg = f"Part {strip_idx} failed. Retrying..." if total_strips > 1 else f"Page {page_idx} failed. Retrying..."
                        update_progress(message=fail_msg)
                        time.sleep(5)  # Add a small delay before trying the strip again

                # ── CLEANING PIPELINE (spec §7, in order) ─────────────────────
                # 1. Strip thinking tokens (belt-and-suspenders; also done in caller)
                cleaned = strip_thinking_tokens(raw_response)

                # 1b. Remove any echoed system-prompt context the model repeated
                cleaned = strip_injected_context(cleaned, running_summary)

                # 2. Remove [[[BOILERPLATE]]]…[[[END_BOILERPLATE]]] blocks
                cleaned = strip_boilerplate_markers(cleaned)

                # 3 + 4. Rule-based boilerplate removal and repeated-line cache check
                cleaned = clean_response_text(cleaned, repeated_lines_cache, page_idx)

                # 5. De-duplicate consecutive identical headings across strips
                if cleaned:
                    lines = cleaned.split('\n')
                    first_idx = next(
                        (i for i, l in enumerate(lines) if l.strip()), None
                    )
                    if first_idx is not None:
                        first_line = lines[first_idx].strip()
                        if first_line.startswith('##') and first_line == last_heading:
                            lines.pop(first_idx)
                            cleaned = '\n'.join(lines).strip()
                        elif first_line.startswith('##'):
                            last_heading = first_line

                # ── POST-PROCESSING CORRECTIONS (spec §8) ─────────────────────
                cleaned = fix_math_formatting(cleaned)
                cleaned = fix_mermaid_fencing(cleaned)
                cleaned = expand_figure_descriptions(cleaned, lm_url, model_id)

                page_cleaned_parts.append(cleaned)

                # Incremental write — file is always complete/valid
                with open(output_path, 'a', encoding='utf-8') as f_out:
                    if total_strips > 1:
                        f_out.write(f'### Part {strip_idx}\n\n{cleaned}\n\n')
                    else:
                        f_out.write(f'{cleaned}\n\n')
                    f_out.flush()

                # Update live preview
                with progress_lock:
                    progress_state['preview_lines'] = (cleaned or '*[empty]*').split('\n')[-8:]
                    progress_state['current_stream'] = ''

                first_line = next(
                    (l for l in (cleaned or '').split('\n') if l.strip()), ''
                )[:100]
                strip_hints.append(first_line)

            # After all strips: update repeated-lines cache with this page's content
            page_md = '\n'.join(page_cleaned_parts)
            update_repeated_lines_cache(page_md, repeated_lines_cache, page_idx)

            # Update running summary
            update_progress(message=f'Updating summary after page {page_idx}…')
            running_summary = update_running_summary(
                lm_url, model_id, running_summary, page_md, page_idx
            )
            with progress_lock:
                progress_state['running_summary'] = running_summary

        # Optional abstract from the final running summary
        update_progress(message='Generating abstract…')
        abstract_msgs = [
            {
                'role': 'system',
                'content': rf"""Write a concise (~150 words) abstract for this paper based on the structured summary below.
Output ONLY the abstract text — no preface, no labels, no formatting.

SUMMARY:
{running_summary}""",
            },
            {'role': 'user', 'content': 'Generate abstract.'},
        ]
        abstract = call_lm_studio_with_retry(lm_url, model_id, abstract_msgs, timeout=30)

        if abstract:
            with open(output_path, 'a', encoding='utf-8') as f_out:
                f_out.write('\n---\n\n# Abstract\n\n' + abstract + '\n')
                f_out.flush()

        update_progress(
            status='complete',
            message='Processing complete!',
            progress_percent=100,
            output_path=output_path,
        )

    except Exception as e:
        update_progress(status='error', error=str(e), message=f'Error: {e}')
        print(f"Processing exception: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Flask routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_pdf():
    if 'pdf_file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['pdf_file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files allowed'}), 400

    lm_url      = request.form.get('lm_url', 'http://localhost:1234/v1').rstrip('/')
    model_id    = request.form.get('model_id', 'qwopus3.5-9b-v3')
    working_dir = request.form.get('working_dir', './working_images')
    output_path = request.form.get('output_path', './output.md')

    def is_truthy(val: str) -> bool:
        return str(val).lower() in ('on', 'true', '1', 'yes')

    enable_split    = is_truthy(request.form.get('enable_split', 'off'))
    num_strips      = max(2, min(6, int(request.form.get('num_strips', 3))))
    overlap_percent = max(1, min(15, int(request.form.get('overlap_percent', 5))))

    per_page_split_enabled = is_truthy(request.form.get('per_page_split_enabled', 'off'))
    per_page_splits_raw    = request.form.get('per_page_splits', '').strip()
    per_page_splits = None
    if per_page_split_enabled and per_page_splits_raw:
        try:
            per_page_splits = [
                max(2, min(6, int(x)))
                for x in per_page_splits_raw.split(',')
                if x.strip()
            ]
            if not per_page_splits:
                per_page_split_enabled = False
        except ValueError:
            per_page_split_enabled = False

    if not model_id:
        return jsonify({'error': 'Model ID required'}), 400

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filename = secure_filename(file.filename)
    pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(pdf_path)

    update_progress(
        status='starting',
        current_page=0,
        total_pages=0,
        current_strip=0,
        total_strips=0,
        message='Initializing…',
        progress_percent=0,
        error=None,
        running_summary='',
        preview_lines=[],
        current_stream='',
        output_path=output_path,
    )

    threading.Thread(
        target=process_paper,
        args=(pdf_path, lm_url, model_id, working_dir, output_path,
              enable_split, num_strips, overlap_percent,
              per_page_split_enabled, per_page_splits),
        daemon=True,
    ).start()

    return jsonify({'message': 'Processing started', 'status': 'starting'})


@app.route('/progress')
def get_progress():
    with progress_lock:
        return jsonify(progress_state.copy())


@app.route('/download')
def download_output():
    path = request.args.get('path', './output.md')
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name='output.md')
    return jsonify({'error': 'Output file not yet available'}), 404


if __name__ == '__main__':
    print("=" * 60)
    print("Document Parser Server")
    print("=" * 60)
    print("Ensure LM Studio is running with a vision model loaded.")
    print("Default URL: http://localhost:1234/v1")
    print("Press Ctrl+C to stop.")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
