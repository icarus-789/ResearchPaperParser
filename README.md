# 📄 Document Parser — LM Studio Vision Pipeline

A production‑ready web application that parses research PDFs using vision‑language models via LM Studio. It renders PDFs to images, optionally splits pages into overlapping strips, streams each model response live in the web UI, and produces a structured Markdown document with equations, figures, diagrams, and layout-aware text flow.

---

## 🚀 Quick Start (5 minutes)

### 1. Install Python Dependencies

This project uses **PyMuPDF** for PDF rendering — no external system packages required.

```bash
pip install -r requirements.txt
```

### 3. Launch LM Studio

1. Open LM Studio desktop app.
2. Load a vision‑capable model (default UI model: `qwopus3.5-9b-v3`).
3. Go to **Local Server** tab.
4. Click **Start Server**.
5. Note the server URL (default: `http://localhost:1234/v1`).
6. Confirm the model ID in the UI if you want to override the default.

### 4. Run Flask App

```bash
python app.py
```

Open browser: http://localhost:5000

---

## 🖥️ Web Interface Guide

### Upload PDF
Drag & drop a PDF file (max 100 MB) or click to select.

### LM Studio Configuration
| Field | Default | Description |
|---|---|---|
| LM Studio URL | `http://localhost:1234/v1` | Base URL of the running LM Studio server |
| Model ID | `qwopus3.5-9b-v3` | Exact model ID reported by LM Studio |

### Paths
| Field | Default | Description |
|---|---|---|
| Working Directory | `./working_images` | Folder where page images (JPEG) are saved |
| Output Markdown Path | `./output.md` | Destination for generated Markdown file |

### Page Splitting Options
- **Enable splitting** (checked by default): Split each page into 2–6 horizontal strips with 1–15% vertical overlap.
  - More strips help with dense pages but increase LLM call count.
  - Unchecked: the full page image is sent per LLM call (faster, higher memory).
- **Number of strips (global)**: 2–6 (default 3) — used for all pages unless per‑page override is enabled.
- **Overlap percentage**: 1–15% (default 5%).

#### Advanced per‑page control (optional)
Check **"Advanced: specify strips per page individually"** to provide a comma‑separated list (e.g. `3,2,3,3,2`). The last value repeats for remaining pages.

### Progress & Preview
- Real‑time progress bar with page/strip counters.
- Status message and error display.
- Live output stream for the current prompt as it is generated.

### After Completion
- Download button appears linking to `output.md`.
- All intermediate images are saved in the working directory.

---

## 📂 Project Structure

```
paper-parser/
├── app.py                 # Flask backend + processing pipeline
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── templates/
│   └── index.html         # Single‑page frontend
├── uploads/               # Temporary uploaded PDFs (auto‑created)
└── working_images/        # Page/strip JPEGs (auto‑created)
```

---

## 🔧 How It Works (Pipeline Details)

### 1. PDF → Images
Uses **PyMuPDF** to render each page as high‑quality JPEG (200 DPI). No external system dependencies required.

### 2. Optional Splitting
If enabled, each page is horizontally segmented into `N` strips with configurable overlap (default 5%). This handles very tall pages and keeps image token count manageable.

### 3. Sequential LLM Calls
For every strip/full‑page image:
- Builds a system prompt containing:
  - Anti‑hallucination directive (describe **only** what is visible).
  - The **cumulative running summary** (structured Markdown outline) from prior pages.
  - Layout awareness for single-, two-, or three-column pages.
  - Formatting rules for equations (LaTeX), diagrams (Mermaid.js), figures (`[Figure]` blocks).
- Sends image + text to LM Studio via `/chat/completions`.
- **Streams the raw response live** to the UI while it is being generated.
- **Cleans the final response**: strips thinking tokens (`<think>`, etc.), removes repeated headers/footers via rule‑based + optional LLM pass, de‑duplicates consecutive section headings.
- **Appends the cleaned content immediately** to `output.md` (incremental writes — file is valid at all times).
- Extracts key hints (first heading/line) to inform next strip on the same page.

### 4. Summary Update
After finishing all strips of a page, the LLM merges that page's content into the running summary, preserving all prior detail and maintaining a coherent outline.

### 5. Abstract Generation (Optional)
When all pages are processed, a final call generates a 150‑word abstract from the running summary.

### 6. Output
The Markdown file is saved to the user‑specified path (`output.md`).

---

## 🧠 Prompt Engineering Notes

- **Low temperature (0.1)** for deterministic, precise outputs.
- **System prompt** enforces literal description, layout awareness, and structured formatting (LaTeX, Mermaid, `[Figure]`).
- **Context window management**: Each image prompt includes the running summary and page-specific hints.
- **Unlimited Max Tokens**: `max_tokens=-1` ensures the model is never artificially cut off, especially crucial for reasoning models that have long thinking processes.
- **Overlap in splitting** helps prevent text loss at strip boundaries.

---

## 🧠 Reasoning Models Support (DeepSeek / QwQ / Qwopus)

The application features **first-class support for reasoning models**:
- **Live Thought Streaming**: If the model provides its thoughts in a separate SSE event field (e.g., `reasoning_content`), the app automatically extracts it, wraps it in `<think>` tags, and streams it live to the web UI so you can watch the model's thought process.
- **Thought Stripping**: The backend safely strips all `<think>`, `<thought>`, and `reasoning_content` blocks from the *final* Markdown output, ensuring your document remains clean and uncluttered.
- **Fallback Logic**: If a reasoning model accidentally outputs its entire response inside the reasoning block, the app will detect the empty content and fallback gracefully to preserve the text.

---

## ⚠️ Error Handling & Retry Logic

- **3 retries** with exponential backoff (2s, 4s, 8s) for failed LM Studio requests.
- **Timeout**: 300 seconds per call.
- **Max Tokens**: Unlimited (`-1`) to safely process lengthy `reasoning` outputs without cutting the model off midway.
- If a strip/page returns no usable content, the app retries that same prompt instead of advancing.
- Live streaming is shown in the web UI for the current prompt only, and is cleared between prompts.

---

## 🛠️ Troubleshooting

### LM Studio connection refused
→ Confirm LM Studio server is running: open http://localhost:1234/v1 in browser (returns 404 is OK).
→ Check URL and model ID fields. Model ID is case‑sensitive.

### Model runs out of memory
→ Switch to a smaller model or **disable splitting** (sends full pages, fewer calls but larger images).
→ Reduce DPI by editing `dpi=200` in `process_paper()` to 150.

### Pillow installation fails on Python 3.13
→ Ensure `requirements.txt` specifies `Pillow>=10.4.0`. Older versions (<10.4) have a Python 3.13 compatibility bug.
→ Run: `pip install --upgrade Pillow`

### Output Markdown missing equations/figures
→ Verify the vision model you selected can actually interpret diagrams and math.

### Port 5000 already in use
→ Change `app.run(port=5000)` in `app.py` to another free port.

---

## 📝 License & Credits

This application is provided as‑is for local research use. It relies on:
- **LM Studio** — local LLM serving
- **Flask** — Python web framework
- **PyMuPDF / Pillow** — PDF rendering and image processing
- **Your vision model** — for parsing

No external API keys are used; all processing is local.

---

## 🔍 Advanced Customization

- **Adjust DPI**: Change `dpi=200` in `process_paper()` → lower for faster but less detail.
- **Change system prompt**: Edit `build_system_prompt()` in `app.py` to tweak instructions.
- **Modify summary merging**: Edit `update_running_summary()` to change aggregation strategy.
- **Add authentication**: Wrap Flask routes with a simple token check before production exposure.

---

## ✉️ Support

For issues related to:
- **LM Studio**: see https://lmstudio.ai/docs
- **This app**: open an issue on the repository (if available)

Happy parsing! 🚀
