"""
build_slides.py — Step 13
==========================

Builds presentation/slides.pptx for a 25-minute talk on the Transformer.

Audience: mixed (some non-experts).
Theme:    light academic (white background, navy text, coral accent).
Code:     one key snippet per architecture component.
Notes:    speaker notes on every slide.

Usage:
    python build_slides.py
Produces:
    presentation/slides.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


# =========================================================================
# Theme
# =========================================================================
PRIMARY = RGBColor(0x0D, 0x1B, 0x2A)   # near-black navy (titles)
BODY    = RGBColor(0x1B, 0x26, 0x3B)   # dark navy (body text)
ACCENT  = RGBColor(0xE6, 0x39, 0x46)   # coral red (highlights, callouts)
MUTED   = RGBColor(0x6C, 0x75, 0x7D)   # gray (captions, secondaries)
SOFT_BG = RGBColor(0xF1, 0xF3, 0xF5)   # very light gray (code blocks, cards)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
ACCENT2 = RGBColor(0x2A, 0x9D, 0x8F)   # teal (secondary accent for compare)

FONT_HEADER = "Cambria"
FONT_BODY   = "Calibri"
FONT_MONO   = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


# =========================================================================
# Helpers
# =========================================================================
def new_pres() -> Presentation:
    p = Presentation()
    p.slide_width = SLIDE_W
    p.slide_height = SLIDE_H
    return p


def blank(pres: Presentation):
    layout = pres.slide_layouts[6]   # fully blank
    return pres.slides.add_slide(layout)


def textbox(slide, text, left, top, width, height,
            size=16, font=FONT_BODY, bold=False, italic=False,
            color=BODY, align=PP_ALIGN.LEFT, line_spacing=1.15):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)

    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return box


def bullets(slide, items, left, top, width, height, size=16, color=BODY,
            bullet_color=ACCENT, gap=0.0):
    """Custom bullets — small accent-colored '•' followed by text."""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    tf.margin_left = Inches(0)
    tf.margin_right = Inches(0)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = 1.2
        if gap and i > 0:
            p.space_before = Pt(int(gap * 12))
        # bullet glyph
        b = p.add_run()
        b.text = "■  "
        b.font.name = FONT_BODY
        b.font.size = Pt(size)
        b.font.bold = True
        b.font.color.rgb = bullet_color
        # text
        r = p.add_run()
        r.text = item
        r.font.name = FONT_BODY
        r.font.size = Pt(size)
        r.font.color.rgb = color
    return box


def title(slide, text, accent_text=None):
    """Slide title in the top-left, with optional accent suffix in coral."""
    # Use one box; 36pt Cambria bold, navy.
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.35),
                                   Inches(12.2), Inches(0.85))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0); tf.margin_bottom = Inches(0)
    tf.margin_left = Inches(0); tf.margin_right = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = text
    r.font.name = FONT_HEADER
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = PRIMARY
    if accent_text:
        r2 = p.add_run()
        r2.text = "  " + accent_text
        r2.font.name = FONT_HEADER
        r2.font.size = Pt(34)
        r2.font.bold = True
        r2.font.color.rgb = ACCENT


def card(slide, left, top, width, height, fill=SOFT_BG, line=None):
    """A rounded rectangle 'card' to group content."""
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(0.75)
    shp.shadow.inherit = False
    # No text inside the shape; we layer textbox on top to control margins.
    shp.text_frame.text = ""
    return shp


def code_block(slide, code, left, top, width, height, size=12):
    """Soft-gray rounded card with monospace code on top."""
    card(slide, left, top, width, height, fill=SOFT_BG)
    box = slide.shapes.add_textbox(
        left + Inches(0.18), top + Inches(0.12),
        width - Inches(0.36), height - Inches(0.24),
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0); tf.margin_bottom = Inches(0)
    tf.margin_left = Inches(0); tf.margin_right = Inches(0)
    for i, line in enumerate(code.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = 1.15
        r = p.add_run()
        r.text = line if line else " "
        r.font.name = FONT_MONO
        r.font.size = Pt(size)
        r.font.color.rgb = PRIMARY


def stat_callout(slide, big_text, label, left, top, width, height,
                 big_color=ACCENT):
    """A 'big number + small label below' block."""
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_top = Inches(0); tf.margin_bottom = Inches(0)
    tf.margin_left = Inches(0); tf.margin_right = Inches(0)
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.LEFT
    r1 = p1.add_run()
    r1.text = big_text
    r1.font.name = FONT_HEADER
    r1.font.size = Pt(64)
    r1.font.bold = True
    r1.font.color.rgb = big_color
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.LEFT
    r2 = p2.add_run()
    r2.text = label
    r2.font.name = FONT_BODY
    r2.font.size = Pt(13)
    r2.font.color.rgb = MUTED


def picture(slide, path, left, top, width=None, height=None):
    if not Path(path).exists():
        # placeholder card if a figure is missing
        box = textbox(slide, f"[missing figure: {path}]",
                      left, top, width or Inches(4), height or Inches(0.5),
                      size=12, color=ACCENT, italic=True)
        return box
    if width is not None and height is not None:
        return slide.shapes.add_picture(path, left, top, width=width, height=height)
    if width is not None:
        return slide.shapes.add_picture(path, left, top, width=width)
    if height is not None:
        return slide.shapes.add_picture(path, left, top, height=height)
    return slide.shapes.add_picture(path, left, top)


def speaker(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def slide_number(slide, n, total):
    textbox(slide, f"{n} / {total}",
            Inches(12.7), Inches(7.05),
            Inches(0.55), Inches(0.3),
            size=10, color=MUTED, align=PP_ALIGN.RIGHT)


def footer(slide, text="Attention Is All You Need  ·  Vaswani et al. 2017"):
    textbox(slide, text,
            Inches(0.55), Inches(7.05),
            Inches(11.5), Inches(0.3),
            size=10, color=MUTED)


# =========================================================================
# Slides
# =========================================================================
FIG = Path("presentation/figures")
TOTAL = 25


def slide_01_title(p):
    s = blank(p)
    # White background card centered
    textbox(s, "Attention Is All You Need",
            Inches(0.8), Inches(2.1), Inches(11.7), Inches(1.4),
            size=60, font=FONT_HEADER, bold=True, color=PRIMARY)
    textbox(s, "A Guided Walk Through the Original Transformer",
            Inches(0.8), Inches(3.3), Inches(11.7), Inches(0.7),
            size=24, font=FONT_HEADER, italic=True, color=ACCENT)
    textbox(s, "Implemented from scratch in pure PyTorch  ·  Trained and analyzed end-to-end",
            Inches(0.8), Inches(4.05), Inches(11.7), Inches(0.5),
            size=16, color=MUTED)
    textbox(s, "<Your Name>     <Course>     <Date>",
            Inches(0.8), Inches(5.6), Inches(11.7), Inches(0.5),
            size=16, color=BODY)
    textbox(s, "Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin · NeurIPS 2017",
            Inches(0.8), Inches(6.2), Inches(11.7), Inches(0.4),
            size=11, color=MUTED, italic=True)
    speaker(s,
        "Welcome. This is a 25-minute walkthrough of the Transformer paper "
        "from 2017 — Attention Is All You Need. The talk is in five parts: "
        "motivation, architecture components, training details, our experiment "
        "results, and what's changed since 2017. The implementation is "
        "from scratch in pure PyTorch, trained and visualized — every figure "
        "in this deck comes from running our own code.")
    slide_number(s, 1, TOTAL)


def slide_02_problem(p):
    s = blank(p)
    title(s, "Sequence modeling before Transformers")
    bullets(s, [
        "RNNs / LSTMs / GRUs process tokens one at a time — inherently sequential.",
        "Long-range dependencies vanish through gradient compression.",
        "Cannot parallelize across positions; training scales with sequence length.",
        "State-of-the-art EN→DE translation in 2017 took ~8 days on 8 GPUs.",
    ], Inches(0.6), Inches(1.55), Inches(7.6), Inches(4.7),
       size=18, gap=0.4)
    # Right-side illustration: a tiny "RNN unrolled" using rounded rectangles.
    base_left, base_top = Inches(8.5), Inches(2.5)
    for i in range(5):
        rect = card(s, base_left + Inches(0.85 * i), base_top,
                    Inches(0.7), Inches(0.7), fill=SOFT_BG)
        textbox(s, f"x{i+1}",
                base_left + Inches(0.85 * i), base_top + Inches(0.18),
                Inches(0.7), Inches(0.4),
                size=14, bold=True, color=BODY, align=PP_ALIGN.CENTER)
        if i < 4:
            arrow = s.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW,
                base_left + Inches(0.85 * i + 0.7), base_top + Inches(0.22),
                Inches(0.15), Inches(0.25))
            arrow.fill.solid(); arrow.fill.fore_color.rgb = ACCENT
            arrow.line.fill.background()
    textbox(s, "Sequential dependency: x₁ must finish before x₂ starts",
            base_left, base_top + Inches(1.1),
            Inches(4.5), Inches(0.5),
            size=12, italic=True, color=MUTED)
    footer(s); slide_number(s, 2, TOTAL)
    speaker(s,
        "Before 2017, sequence modeling meant RNNs — LSTMs, GRUs, the lot. "
        "They had two structural problems. First, they're inherently sequential: "
        "you have to finish processing token N before you can process N+1, so you "
        "can't parallelize across positions. Second, long-range dependencies have "
        "to flow through the hidden state token-by-token, and gradients vanish or "
        "explode. State of the art translation in 2017 took eight days on eight "
        "GPUs. The field needed something better.")


def slide_03_big_idea(p):
    s = blank(p)
    title(s, "The big idea:", "pure attention")
    textbox(s,
        'Replace recurrence and convolution entirely with attention. '
        'Every token can attend to every other token in a single, parallelizable operation.',
        Inches(0.6), Inches(1.5), Inches(12.1), Inches(1.0),
        size=18, color=BODY)
    # Three benefit cards
    cards_y = Inches(3.0)
    cw, ch = Inches(3.9), Inches(3.0)
    gap = Inches(0.2)
    for i, (h, t) in enumerate([
        ("Parallelizable",
         "Every position is computed simultaneously — no sequential bottleneck."),
        ("No vanishing gradients",
         "A direct attention path between any two positions, no matter how far apart."),
        ("Scales to long sequences",
         "Training is O(n²·d) but the depth of the dependency path is O(1)."),
    ]):
        x = Inches(0.55) + (cw + gap) * i
        card(s, x, cards_y, cw, ch, fill=SOFT_BG)
        textbox(s, h,
                x + Inches(0.3), cards_y + Inches(0.3),
                cw - Inches(0.6), Inches(0.6),
                size=20, font=FONT_HEADER, bold=True, color=ACCENT)
        textbox(s, t,
                x + Inches(0.3), cards_y + Inches(1.0),
                cw - Inches(0.6), ch - Inches(1.2),
                size=15, color=BODY)
    footer(s); slide_number(s, 3, TOTAL)
    speaker(s,
        "The Transformer's central proposition is provocative: throw away "
        "recurrence entirely. Use only attention. This sounded radical at the "
        "time but it solves all three problems at once. Computation parallelizes, "
        "the gradient path between any two positions is constant, and you scale "
        "to longer sequences much more gracefully. The cost is O(n²) attention "
        "memory, but for the sequence lengths people cared about in 2017, that "
        "was a fine trade.")


def slide_04_architecture(p):
    s = blank(p)
    title(s, "Architecture overview")
    # Two stacked towers
    tower_w = Inches(3.6)
    tower_h = Inches(4.6)
    enc_x = Inches(2.0)
    dec_x = Inches(7.7)
    tower_y = Inches(1.6)

    # Encoder card
    card(s, enc_x, tower_y, tower_w, tower_h, fill=SOFT_BG)
    textbox(s, "Encoder", enc_x, tower_y + Inches(0.15),
            tower_w, Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=PRIMARY,
            align=PP_ALIGN.CENTER)
    enc_layers = ["Self-attention", "Feed-forward",
                  "Self-attention", "Feed-forward",
                  "(N layers)"]
    for i, lab in enumerate(enc_layers):
        textbox(s, lab,
                enc_x + Inches(0.2), tower_y + Inches(0.7 + 0.7 * i),
                tower_w - Inches(0.4), Inches(0.5),
                size=14, color=BODY, align=PP_ALIGN.CENTER,
                italic=("layers" in lab))

    # Decoder card
    card(s, dec_x, tower_y, tower_w, tower_h, fill=SOFT_BG)
    textbox(s, "Decoder", dec_x, tower_y + Inches(0.15),
            tower_w, Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=PRIMARY,
            align=PP_ALIGN.CENTER)
    dec_layers = ["Masked self-attention", "Cross-attention",
                  "Feed-forward", "(N layers)", "Linear → softmax"]
    for i, lab in enumerate(dec_layers):
        textbox(s, lab,
                dec_x + Inches(0.2), tower_y + Inches(0.7 + 0.7 * i),
                tower_w - Inches(0.4), Inches(0.5),
                size=14, color=BODY, align=PP_ALIGN.CENTER,
                italic=("layers" in lab))

    # Cross-attention arrow between them
    arrow = s.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW,
        enc_x + tower_w + Inches(0.05), tower_y + Inches(2.0),
        Inches(1.95), Inches(0.5))
    arrow.fill.solid(); arrow.fill.fore_color.rgb = ACCENT
    arrow.line.fill.background()
    textbox(s, "memory (K, V)",
            enc_x + tower_w + Inches(0.05), tower_y + Inches(1.55),
            Inches(1.95), Inches(0.4),
            size=11, italic=True, color=ACCENT, align=PP_ALIGN.CENTER)

    # Inputs / outputs
    textbox(s, "src tokens → embeddings + PE",
            enc_x, tower_y + tower_h + Inches(0.15),
            tower_w, Inches(0.4),
            size=12, color=MUTED, align=PP_ALIGN.CENTER)
    textbox(s, "tgt tokens → embeddings + PE",
            dec_x, tower_y + tower_h + Inches(0.15),
            tower_w, Inches(0.4),
            size=12, color=MUTED, align=PP_ALIGN.CENTER)

    footer(s); slide_number(s, 4, TOTAL)
    speaker(s,
        "Here's the big picture. Two towers: an encoder on the left, a decoder "
        "on the right. The encoder reads the source — let's say an English "
        "sentence — and produces what the paper calls memory: one contextual "
        "vector per source position. The decoder uses two kinds of attention: "
        "masked self-attention so it can't peek at future tokens, and "
        "cross-attention to pull from the encoder's memory. We'll zoom into "
        "every component over the next ten slides.")


def slide_05_flow(p):
    s = blank(p)
    title(s, "How information flows through the model")
    steps = [
        ("1", "Tokens",         "Source IDs → embeddings × √d_model + positional encoding."),
        ("2", "Encoder",        "N layers of (self-attention → feed-forward). Output: memory."),
        ("3", "Decoder input",  "Target IDs → embeddings + positional encoding (shifted right)."),
        ("4", "Decoder",        "Masked self-attn, then cross-attn over memory, then feed-forward."),
        ("5", "Output",         "Linear → vocab logits → argmax (or softmax during training)."),
    ]
    y = Inches(1.55)
    h = Inches(0.95)
    for n, head, txt in steps:
        # numbered circle
        circ = s.shapes.add_shape(MSO_SHAPE.OVAL,
                                  Inches(0.6), y, Inches(0.7), Inches(0.7))
        circ.fill.solid(); circ.fill.fore_color.rgb = ACCENT
        circ.line.fill.background()
        textbox(s, n,
                Inches(0.6), y + Inches(0.05),
                Inches(0.7), Inches(0.65),
                size=22, font=FONT_HEADER, bold=True, color=WHITE,
                align=PP_ALIGN.CENTER)
        textbox(s, head,
                Inches(1.55), y + Inches(0.0),
                Inches(2.6), Inches(0.5),
                size=18, font=FONT_HEADER, bold=True, color=PRIMARY)
        textbox(s, txt,
                Inches(4.2), y + Inches(0.05),
                Inches(8.5), Inches(0.7),
                size=15, color=BODY)
        y += h + Inches(0.1)
    footer(s); slide_number(s, 5, TOTAL)
    speaker(s,
        "Here's the data flow at a high level. We tokenize, embed, add positions, "
        "run through the encoder, then start generating with the decoder. "
        "The decoder gets a shifted target sequence — we'll talk about why later. "
        "Every step is fully parallel within a sequence; only the autoregressive "
        "generation at inference time has to be sequential.")


def slide_06_embeddings(p):
    s = blank(p)
    title(s, "Token embeddings")
    bullets(s, [
        "Each vocabulary token gets a learned d_model-dimensional vector.",
        "Embeddings are multiplied by √d_model before adding positional encoding.",
        "Without scaling, position dominates the token signal in early training.",
    ], Inches(0.6), Inches(1.55), Inches(7.5), Inches(2.5),
       size=17, gap=0.4)
    code_block(s,
        "class TokenEmbedding(nn.Module):\n"
        "    def __init__(self, vocab_size, d_model, pad_idx=0):\n"
        "        super().__init__()\n"
        "        self.embedding = nn.Embedding(\n"
        "            vocab_size, d_model, padding_idx=pad_idx)\n"
        "        self.scale = math.sqrt(d_model)\n"
        "\n"
        "    def forward(self, tokens):\n"
        "        return self.embedding(tokens) * self.scale",
        Inches(8.4), Inches(1.55), Inches(4.5), Inches(3.6), size=12)
    textbox(s,
        '"In the embedding layers, we multiply those weights by √d_model."  '
        '— Vaswani et al. 2017, §3.4',
        Inches(0.6), Inches(5.5), Inches(12.1), Inches(0.5),
        size=12, italic=True, color=MUTED)
    footer(s); slide_number(s, 6, TOTAL)
    speaker(s,
        "Embeddings are standard. The only subtle detail is the √d_model scaling. "
        "PyTorch's nn.Embedding initializes with standard deviation around "
        "1/sqrt(d_model). Positional encodings have unit magnitude. So if you "
        "don't scale, the position signal completely dominates the token signal "
        "in early training. The √d_model multiplication brings them onto the "
        "same scale.")


def slide_07_pe_math(p):
    s = blank(p)
    title(s, "Sinusoidal positional encoding", "(paper Eq. 3)")
    # Equation card
    card(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(1.4), fill=SOFT_BG)
    textbox(s,
        "PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )",
        Inches(0.85), Inches(1.65), Inches(11.6), Inches(0.5),
        size=22, font=FONT_MONO, color=PRIMARY)
    textbox(s,
        "PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )",
        Inches(0.85), Inches(2.15), Inches(11.6), Inches(0.5),
        size=22, font=FONT_MONO, color=PRIMARY)

    bullets(s, [
        "For any fixed offset k, PE(pos+k) is a linear function of PE(pos).",
        "Different dimensions get different wavelengths — fine resolution in low dims, coarse in high dims.",
        "No learnable parameters — saves training and generalizes to longer sequences.",
    ], Inches(0.6), Inches(3.3), Inches(12.1), Inches(3.0),
       size=16, gap=0.4)
    footer(s); slide_number(s, 7, TOTAL)
    speaker(s,
        "Self-attention has no built-in notion of order — it treats its input "
        "as a set. So we have to inject position info. The paper picks "
        "sinusoidal functions of the position, with different frequencies in "
        "different embedding dimensions. The clever property: for any fixed "
        "offset k, the position encoding at pos+k is a linear function of the "
        "encoding at pos. That means the model can learn to attend to relative "
        "positions just by learning a linear transform. And because it's "
        "deterministic, it generalizes to longer sequences than what we trained on.")


def slide_08_pe_visual(p):
    s = blank(p)
    title(s, "What the encoding actually looks like")
    picture(s, str(FIG / "positional_encoding.png"),
            Inches(1.2), Inches(1.5),
            width=Inches(11.0))
    textbox(s,
        "128 positions × 64 dimensions.  Striped: high-frequency on the left, low-frequency on the right.",
        Inches(0.6), Inches(6.55), Inches(12.1), Inches(0.4),
        size=12, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s); slide_number(s, 8, TOTAL)
    speaker(s,
        "Here's the encoding matrix as a heatmap. Each row is a position, each "
        "column is one of the 64 embedding dimensions. The leftmost columns "
        "have the highest-frequency sine waves — they encode fine-grained "
        "position. The rightmost columns have very low frequency — they barely "
        "change between adjacent positions. Together, every position gets a "
        "unique fingerprint vector that the model can read.")


def slide_09_attention(p):
    s = blank(p)
    title(s, "Scaled dot-product attention", "(paper Eq. 1)")
    # Equation
    card(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(1.0), fill=SOFT_BG)
    textbox(s,
        "Attention(Q, K, V) = softmax( Q · Kᵀ / √d_k ) · V",
        Inches(0.85), Inches(1.65), Inches(11.6), Inches(0.7),
        size=24, font=FONT_MONO, bold=True, color=PRIMARY,
        align=PP_ALIGN.CENTER)

    # Three labeled cards: Q, K, V
    y = Inches(2.9)
    h = Inches(2.0)
    cw = Inches(3.95)
    for i, (h_, t_, color) in enumerate([
        ("Query (Q)",   "What am I looking for?",         ACCENT),
        ("Keys (K)",    "What can each position offer?",  ACCENT2),
        ("Values (V)",  "What gets returned if matched?", PRIMARY),
    ]):
        x = Inches(0.6) + (cw + Inches(0.15)) * i
        card(s, x, y, cw, h, fill=SOFT_BG)
        textbox(s, h_,
                x + Inches(0.3), y + Inches(0.25),
                cw - Inches(0.6), Inches(0.5),
                size=20, font=FONT_HEADER, bold=True, color=color)
        textbox(s, t_,
                x + Inches(0.3), y + Inches(0.85),
                cw - Inches(0.6), Inches(1.0),
                size=14, color=BODY)
    bullets(s, [
        "Step 1: Q · Kᵀ — similarity score for every (query, key) pair.",
        "Step 2: divide by √d_k to keep variance manageable.",
        "Step 3: softmax → probability distribution over keys.",
        "Step 4: weighted sum of V — the new vector for each query.",
    ], Inches(0.6), Inches(5.1), Inches(12.1), Inches(2.2),
       size=14, gap=0.2)
    footer(s); slide_number(s, 9, TOTAL)
    speaker(s,
        "This is the central equation of the paper. For each query — think of "
        "it as 'what is this token looking for?' — we compute a similarity "
        "score against every key. We turn those scores into a probability "
        "distribution with softmax. Then we use that distribution to weight a "
        "sum of value vectors. The output is one new vector per query that "
        "has 'attended to' the relevant parts of the input.")


def slide_10_scaling(p):
    s = blank(p)
    title(s, "Why divide by √d_k?")
    bullets(s, [
        "For random Q, K with components ~ N(0, 1), the dot product q·k has variance proportional to d_k.",
        "Large logits push softmax into saturated regions where gradients are essentially zero.",
        "Dividing by √d_k keeps the variance ≈ 1, regardless of dimension.",
        "Without scaling, training stalls in deep models with high d_k.",
    ], Inches(0.6), Inches(1.6), Inches(12.1), Inches(3.6),
       size=17, gap=0.5)
    # Highlight call-out
    card(s, Inches(0.6), Inches(5.6), Inches(12.1), Inches(1.2), fill=SOFT_BG, line=ACCENT)
    textbox(s,
        '"We suspect that for large values of d_k, the dot products grow large in magnitude, '
        'pushing the softmax into regions where it has extremely small gradients."',
        Inches(0.85), Inches(5.85), Inches(11.6), Inches(0.8),
        size=14, italic=True, color=BODY, align=PP_ALIGN.LEFT)
    footer(s); slide_number(s, 10, TOTAL)
    speaker(s,
        "This is the one detail in the equation that's not obvious. As "
        "d_k grows, the dot products q·k grow proportionally — variance goes "
        "up. Large logits push softmax into saturated regions where the "
        "gradient is essentially zero, and training stalls. Dividing by "
        "sqrt(d_k) keeps the logit variance roughly 1 regardless of dimension. "
        "It's a one-character change with massive consequences.")


def slide_11_multihead(p):
    s = blank(p)
    title(s, "Multi-head attention", "(paper §3.2.2)")
    card(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(1.6), fill=SOFT_BG)
    textbox(s,
        "MultiHead(Q, K, V) = Concat(head₁, …, head_h) · Wᴼ",
        Inches(0.85), Inches(1.6), Inches(11.6), Inches(0.55),
        size=22, font=FONT_MONO, bold=True, color=PRIMARY,
        align=PP_ALIGN.CENTER)
    textbox(s,
        "where head_i = Attention(Q · Wᵢ𝑸,  K · Wᵢ𝑲,  V · Wᵢ𝑽)",
        Inches(0.85), Inches(2.15), Inches(11.6), Inches(0.55),
        size=18, font=FONT_MONO, color=BODY,
        align=PP_ALIGN.CENTER)
    textbox(s,
        "with d_k = d_v = d_model / h",
        Inches(0.85), Inches(2.65), Inches(11.6), Inches(0.45),
        size=14, italic=True, color=MUTED,
        align=PP_ALIGN.CENTER)

    bullets(s, [
        "h parallel attentions, each in its own learned subspace of width d_model/h.",
        "Total parameter count is roughly the same as single-head with full d_model.",
        "Heads can specialize: one tracks adjacent tokens, another long-range coreference.",
    ], Inches(0.6), Inches(3.4), Inches(12.1), Inches(2.6),
       size=16, gap=0.4)
    textbox(s,
        '"Multi-head attention allows the model to jointly attend to information '
        'from different representation subspaces at different positions." — §3.2.2',
        Inches(0.6), Inches(6.3), Inches(12.1), Inches(0.5),
        size=12, italic=True, color=MUTED)
    footer(s); slide_number(s, 11, TOTAL)
    speaker(s,
        "Single-head attention has one set of Q/K/V projections, so it can "
        "learn one type of relationship. Multi-head splits d_model into h "
        "narrower subspaces and runs h parallel attentions. Each head can "
        "specialize on something different — adjacent tokens, long-range "
        "coreference, syntactic structure. The parameter count is roughly the "
        "same; you've just rearranged how attention can specialize. We'll see "
        "in our results that this trick really matters.")


def slide_12_ffn(p):
    s = blank(p)
    title(s, "Position-wise feed-forward")
    card(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(0.95), fill=SOFT_BG)
    textbox(s,
        "FFN(x) = max(0, x·W₁ + b₁) · W₂ + b₂",
        Inches(0.85), Inches(1.65), Inches(11.6), Inches(0.65),
        size=22, font=FONT_MONO, bold=True, color=PRIMARY,
        align=PP_ALIGN.CENTER)
    bullets(s, [
        "A two-layer MLP with ReLU, applied to each position independently and identically.",
        "No mixing across positions — that's attention's job. Attention and FFN alternate.",
        "Inner dim d_ff = 4 × d_model. Most of a Transformer's parameters live here.",
    ], Inches(0.6), Inches(2.7), Inches(7.6), Inches(3.5),
       size=16, gap=0.4)
    code_block(s,
        "class PositionwiseFeedForward(nn.Module):\n"
        "    def __init__(self, d_model, d_ff, dropout=0.1):\n"
        "        super().__init__()\n"
        "        self.linear1 = nn.Linear(d_model, d_ff)\n"
        "        self.dropout = nn.Dropout(dropout)\n"
        "        self.linear2 = nn.Linear(d_ff, d_model)\n"
        "\n"
        "    def forward(self, x):\n"
        "        x = F.relu(self.linear1(x))\n"
        "        return self.linear2(self.dropout(x))",
        Inches(8.3), Inches(2.7), Inches(4.5), Inches(3.6), size=11)
    footer(s); slide_number(s, 12, TOTAL)
    speaker(s,
        "The simplest module in the architecture but with a key property: "
        "position-wise. Every token's vector goes through the same MLP "
        "independently — there's no mixing across positions. That mixing is "
        "attention's job. The two roles alternate: attention mixes across "
        "positions, FFN refines each position. Inner dim is 4× the model "
        "size, and these layers actually account for most of the parameters "
        "in a base Transformer.")


def slide_13_residual_ln(p):
    s = blank(p)
    title(s, "Residual + LayerNorm: the wrapper")
    card(s, Inches(0.6), Inches(1.5), Inches(12.1), Inches(0.95), fill=SOFT_BG)
    textbox(s,
        "y = LayerNorm( x + Dropout( Sublayer(x) ) )       (Post-LN, paper)",
        Inches(0.85), Inches(1.65), Inches(11.6), Inches(0.65),
        size=20, font=FONT_MONO, bold=True, color=PRIMARY,
        align=PP_ALIGN.CENTER)

    # Two cards explaining Residual and LayerNorm
    cw, ch = Inches(5.95), Inches(3.3)
    y = Inches(2.7)
    card(s, Inches(0.6), y, cw, ch, fill=SOFT_BG)
    textbox(s, "Residual",
            Inches(0.85), y + Inches(0.2), cw - Inches(0.5), Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=ACCENT)
    textbox(s,
        "Adds the input back to the sublayer output: x + Sublayer(x).\n"
        "Creates a 'gradient highway' that makes deep stacks trainable. "
        "Without residuals, gradients vanish through 6+ layers of attention.",
        Inches(0.85), y + Inches(0.85),
        cw - Inches(0.5), ch - Inches(1.0),
        size=14, color=BODY)

    card(s, Inches(0.6) + cw + Inches(0.2), y, cw, ch, fill=SOFT_BG)
    textbox(s, "LayerNorm",
            Inches(0.85) + cw + Inches(0.2), y + Inches(0.2),
            cw - Inches(0.5), Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=ACCENT2)
    textbox(s,
        "Normalizes each token's vector to unit variance.\n"
        "Stabilizes activations between layers — without it, scales drift "
        "and training becomes unstable.",
        Inches(0.85) + cw + Inches(0.2), y + Inches(0.85),
        cw - Inches(0.5), ch - Inches(1.0),
        size=14, color=BODY)
    textbox(s,
        "Modern variant: Pre-LN — y = x + Dropout( Sublayer( LayerNorm(x) ) ) — easier to train at depth.",
        Inches(0.6), Inches(6.4), Inches(12.1), Inches(0.5),
        size=12, italic=True, color=MUTED)
    footer(s); slide_number(s, 13, TOTAL)
    speaker(s,
        "Every sublayer is wrapped in two things. Residual connections give "
        "gradients a direct path around the sublayer — without them, deep "
        "stacks fail to train. LayerNorm normalizes each token's vector to "
        "unit variance — without it, activation scales drift between layers "
        "and training becomes unstable. The original paper applies LayerNorm "
        "AFTER the residual add — Post-LN. Modern Transformers from GPT-2 "
        "onward use Pre-LN, which is more stable at depth and is one reason "
        "you can train hundred-billion-parameter models today.")


def slide_14_encoder(p):
    s = blank(p)
    title(s, "One encoder layer = self-attn + FFN")
    code_block(s,
        "class EncoderLayer(nn.Module):\n"
        "    def forward(self, x, src_mask=None):\n"
        "        # Sublayer 1: self-attention with residual + LN\n"
        "        a = self.self_attn(x, x, x, mask=src_mask)\n"
        "        x = self.norm1(x + self.dropout1(a))\n"
        "\n"
        "        # Sublayer 2: feed-forward with residual + LN\n"
        "        f = self.feed_forward(x)\n"
        "        x = self.norm2(x + self.dropout2(f))\n"
        "        return x",
        Inches(0.6), Inches(1.55), Inches(7.5), Inches(4.0), size=12)
    bullets(s, [
        "Self-attention: every position attends to every other — full bidirectional context.",
        "FFN: per-position transformation, no cross-position mixing.",
        "Stack N=6 of these in the original paper. We used N=2 for the toy task.",
    ], Inches(8.3), Inches(1.7), Inches(4.6), Inches(4.0),
       size=14, gap=0.4)
    footer(s); slide_number(s, 14, TOTAL)
    speaker(s,
        "Here's an entire encoder layer in 9 lines of forward(). Two "
        "sublayers: self-attention and feed-forward. Each is wrapped in "
        "residual + dropout + LayerNorm. Stack N of these and you have an "
        "encoder. The paper uses N equals 6. Our toy task used 2 — and we "
        "still got 96% accuracy.")


def slide_15_decoder(p):
    s = blank(p)
    title(s, "One decoder layer = three sublayers")
    code_block(s,
        "class DecoderLayer(nn.Module):\n"
        "    def forward(self, y, memory, tgt_mask=None, src_mask=None):\n"
        "        # 1. Masked self-attention (causal mask)\n"
        "        a = self.self_attn(y, y, y, mask=tgt_mask)\n"
        "        y = self.norm1(y + self.dropout1(a))\n"
        "\n"
        "        # 2. Cross-attention to encoder memory\n"
        "        c = self.cross_attn(y, memory, memory, mask=src_mask)\n"
        "        y = self.norm2(y + self.dropout2(c))\n"
        "\n"
        "        # 3. Feed-forward\n"
        "        f = self.feed_forward(y)\n"
        "        y = self.norm3(y + self.dropout3(f))\n"
        "        return y",
        Inches(0.6), Inches(1.55), Inches(7.8), Inches(4.7), size=11)
    bullets(s, [
        "Masked self-attention: position i can only see positions 0..i.",
        "Cross-attention: Queries from decoder, K/V from encoder memory — the only path source→target.",
        "Same FFN as encoder.  Stack N decoder layers.",
    ], Inches(8.6), Inches(1.7), Inches(4.4), Inches(4.5),
       size=14, gap=0.4)
    footer(s); slide_number(s, 15, TOTAL)
    speaker(s,
        "The decoder has three sublayers. The new one is cross-attention — "
        "queries come from the decoder, keys and values come from the "
        "encoder's memory. This is the only place in the entire architecture "
        "where information from the source enters the target stream. The other "
        "novelty is that self-attention here is masked — position i can only "
        "attend to positions 0 through i, so the decoder can't peek at future "
        "tokens during training.")


def slide_16_masking(p):
    s = blank(p)
    title(s, "Two kinds of masks")

    # Two cards
    cw, ch = Inches(5.95), Inches(5.0)
    y = Inches(1.6)
    card(s, Inches(0.6), y, cw, ch, fill=SOFT_BG)
    textbox(s, "Padding mask",
            Inches(0.85), y + Inches(0.2), cw - Inches(0.5), Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=ACCENT)
    textbox(s,
        "Hides <PAD> tokens that exist only to make sequences the same length. "
        "We don't want attention spent on padding.",
        Inches(0.85), y + Inches(0.85),
        cw - Inches(0.5), Inches(1.5),
        size=14, color=BODY)
    code_block(s,
        "mask = (seq != PAD)\n"
        "       .unsqueeze(1).unsqueeze(2)\n"
        "# shape: [B, 1, 1, seq_len]",
        Inches(0.85), y + Inches(2.6), cw - Inches(0.5), Inches(2.0), size=13)

    card(s, Inches(0.6) + cw + Inches(0.2), y, cw, ch, fill=SOFT_BG)
    textbox(s, "Causal mask",
            Inches(0.85) + cw + Inches(0.2), y + Inches(0.2),
            cw - Inches(0.5), Inches(0.5),
            size=20, font=FONT_HEADER, bold=True, color=ACCENT2)
    textbox(s,
        "Lower-triangular: position i can attend only to positions 0..i. "
        "Stops the decoder from cheating by reading future tokens during training.",
        Inches(0.85) + cw + Inches(0.2), y + Inches(0.85),
        cw - Inches(0.5), Inches(1.5),
        size=14, color=BODY)
    code_block(s,
        "mask = torch.tril(\n"
        "    torch.ones(L, L,\n"
        "               dtype=torch.bool))",
        Inches(0.85) + cw + Inches(0.2), y + Inches(2.6),
        cw - Inches(0.5), Inches(2.0), size=13)
    footer(s); slide_number(s, 16, TOTAL)
    speaker(s,
        "Two masks. Padding mask hides PAD tokens — they only exist to make "
        "sequences uniform length, so we don't want attention on them. Causal "
        "mask is lower triangular: position i can attend only to positions 0 "
        "through i. Without it, the decoder during training would just copy "
        "the next token directly, since teacher forcing feeds it the entire "
        "target sequence at once. The causal mask is what forces the model to "
        "actually predict.")


def slide_17_training(p):
    s = blank(p)
    title(s, "Training the original Transformer")
    cards = [
        ("Adam optimizer",
         "β₁ = 0.9,  β₂ = 0.98,  ε = 10⁻⁹",
         "Tighter β₂ than the default (0.999) — better for short-cycle stats in this regime."),
        ("Noam LR schedule",
         "lr = d_model⁻⁰·⁵ · min(step⁻⁰·⁵, step · warmup⁻¹·⁵)",
         "Linear warmup, then 1/√step decay. Warmup prevents early instability."),
        ("Label smoothing",
         "ε_ls = 0.1 (cross-entropy)",
         "Stops the model from being overconfident. Helps perplexity AND BLEU."),
    ]
    y = Inches(1.55)
    h = Inches(1.7)
    for hdr, eq, txt in cards:
        card(s, Inches(0.6), y, Inches(12.1), h, fill=SOFT_BG)
        textbox(s, hdr,
                Inches(0.9), y + Inches(0.15), Inches(3.5), Inches(0.5),
                size=18, font=FONT_HEADER, bold=True, color=ACCENT)
        textbox(s, eq,
                Inches(0.9), y + Inches(0.7), Inches(11.5), Inches(0.5),
                size=14, font=FONT_MONO, color=PRIMARY)
        textbox(s, txt,
                Inches(0.9), y + Inches(1.15), Inches(11.5), Inches(0.5),
                size=13, color=BODY)
        y += h + Inches(0.1)
    footer(s); slide_number(s, 17, TOTAL)
    speaker(s,
        "Three training tricks worth knowing. Adam with β₂ = 0.98 instead of "
        "the usual 0.999 — that's a tighter exponential average, more "
        "responsive in this regime. The Noam learning rate schedule with "
        "linear warmup followed by 1/sqrt(step) decay — without it, you get "
        "early instability. And label smoothing with epsilon 0.1, which "
        "prevents the model from being overconfident and improves both "
        "perplexity and BLEU. We use all three in our training script.")


def slide_18_task(p):
    s = blank(p)
    title(s, "Our task: reverse a sequence")

    # Example boxes
    eg_y = Inches(1.6)
    card(s, Inches(0.6), eg_y, Inches(7.4), Inches(2.4), fill=SOFT_BG)
    textbox(s, "Example",
            Inches(0.85), eg_y + Inches(0.15),
            Inches(7.0), Inches(0.4),
            size=16, font=FONT_HEADER, bold=True, color=ACCENT)
    textbox(s, "src:   <BOS>  3  7  1  5  2  <EOS>",
            Inches(0.85), eg_y + Inches(0.7),
            Inches(7.0), Inches(0.5),
            size=18, font=FONT_MONO, bold=True, color=PRIMARY)
    textbox(s, "tgt:   <BOS>  2  5  1  7  3  <EOS>",
            Inches(0.85), eg_y + Inches(1.3),
            Inches(7.0), Inches(0.5),
            size=18, font=FONT_MONO, bold=True, color=PRIMARY)
    textbox(s, "Vocab: 19 tokens (<PAD>, <BOS>, <EOS>, 16 content).  Lengths: 5–10.",
            Inches(0.85), eg_y + Inches(1.85),
            Inches(7.0), Inches(0.4),
            size=12, italic=True, color=MUTED)

    # Why this task
    bullets(s, [
        "Tests positional encoding directly — without PE, this task is unsolvable.",
        "Trains end-to-end on CPU in 3-5 minutes per run.",
        "Attention maps converge to a clean anti-diagonal — perfect for visualization.",
    ], Inches(8.2), Inches(1.7), Inches(4.7), Inches(4.0),
       size=15, gap=0.4)

    footer(s); slide_number(s, 18, TOTAL)
    speaker(s,
        "We need a CPU-friendly task. Reverse-the-sequence is ideal: trains in "
        "minutes, tests positional encoding directly — without it, the task is "
        "unsolvable — and the attention maps converge to a clean anti-diagonal "
        "we can visualize on slides. We use a 19-token vocabulary, sequence "
        "lengths 5 to 10. Generated synthetically on the fly.")


def slide_19_baseline(p):
    s = blank(p)
    title(s, "Baseline result")

    # Big stat callouts on the left
    stat_callout(s, "96.2%", "Validation sequence accuracy",
                 Inches(0.6), Inches(1.6), Inches(5.0), Inches(2.0),
                 big_color=ACCENT)
    stat_callout(s, "928K", "Trainable parameters",
                 Inches(0.6), Inches(3.7), Inches(5.0), Inches(1.4),
                 big_color=PRIMARY)
    stat_callout(s, "264 s", "Total training time, 8 epochs, CPU",
                 Inches(0.6), Inches(5.1), Inches(5.0), Inches(1.4),
                 big_color=PRIMARY)

    # Right: progression text
    card(s, Inches(6.0), Inches(1.6), Inches(6.7), Inches(5.1), fill=SOFT_BG)
    textbox(s, "Per-epoch val_seq_acc",
            Inches(6.25), Inches(1.75), Inches(6.3), Inches(0.5),
            size=18, font=FONT_HEADER, bold=True, color=ACCENT)
    progression = (
        "epoch 1   0.082   ← random guessing\n"
        "epoch 2   0.392\n"
        "epoch 3   0.787   ← phase transition\n"
        "epoch 4   0.750\n"
        "epoch 5   0.883\n"
        "epoch 6   0.887\n"
        "epoch 7   0.879\n"
        "epoch 8   0.962   ← best"
    )
    code_block(s, progression,
               Inches(6.25), Inches(2.4),
               Inches(6.3), Inches(4.1), size=14)
    footer(s); slide_number(s, 19, TOTAL)
    speaker(s,
        "The baseline configuration — 2 layers, 4 heads, d_model=128 — reaches "
        "96.2% sequence accuracy in 4.4 minutes on CPU. Note the dip at epoch 4 "
        "and recovery at 5 — that's a real training artifact. The phase "
        "transition between epochs 2 and 3 is also worth pointing out: the "
        "model goes from random guessing to actually solving the task in one "
        "epoch.")


def slide_20_sweep_table(p):
    s = blank(p)
    title(s, "Hyperparameter sweep — five runs, one variable changed")

    # Table built from rectangles
    headers = ["Run", "What changed", "best val_seq_acc", "params", "wall (s)"]
    rows = [
        ["small_model",          "d_model 128 → 32, d_ff 512 → 128", "0.986",  "~80K",  "77"],
        ["baseline",             "(reference)",                       "0.962",  "928K",  "264"],
        ["no_label_smoothing",   "label smoothing 0.1 → 0.0",         "0.941",  "928K",  "253"],
        ["single_head",          "n_heads 4 → 1",                     "0.844",  "928K",  "267"],
        ["deep",                 "n_layers 2 → 4",                    "0.814",  "1.7M",  "486"],
    ]
    col_widths = [Inches(2.0), Inches(4.6), Inches(2.4), Inches(1.6), Inches(1.5)]
    cum = [Inches(0.6)]
    for w in col_widths[:-1]:
        cum.append(cum[-1] + w)

    # Header row
    hy = Inches(1.55)
    rh = Inches(0.5)
    for i, h in enumerate(headers):
        card(s, cum[i], hy, col_widths[i], rh, fill=PRIMARY)
        textbox(s, h,
                cum[i] + Inches(0.1), hy + Inches(0.1),
                col_widths[i] - Inches(0.2), rh - Inches(0.1),
                size=13, font=FONT_HEADER, bold=True, color=WHITE)

    # Body rows
    for ri, row in enumerate(rows):
        ry = hy + rh + Inches(0.05) + ri * (rh + Inches(0.06))
        # alternate row tint
        bg = SOFT_BG if ri % 2 == 0 else WHITE
        # Highlight winner and loser
        run_color = BODY
        if row[0] == "small_model":
            run_color = ACCENT2
        elif row[0] == "deep":
            run_color = ACCENT
        for ci, val in enumerate(row):
            card(s, cum[ci], ry, col_widths[ci], rh, fill=bg)
            textbox(s, val,
                    cum[ci] + Inches(0.1), ry + Inches(0.1),
                    col_widths[ci] - Inches(0.2), rh - Inches(0.1),
                    size=13, color=(run_color if ci == 0 else BODY),
                    bold=(ci == 0))

    # Takeaway boxes
    ty = Inches(5.45)
    th = Inches(1.4)
    cw = Inches(3.95)
    cards_t = [
        ("Smaller WON",
         "On easy tasks, capacity is not the bottleneck.",
         ACCENT2),
        ("Multi-head matters",
         "1 head dropped from 96% to 84% with same parameter count.",
         ACCENT),
        ("Depth ≠ free",
         "Doubling layers hurt, despite 2x parameters.",
         ACCENT),
    ]
    for i, (h_, t_, c) in enumerate(cards_t):
        x = Inches(0.6) + (cw + Inches(0.15)) * i
        card(s, x, ty, cw, th, fill=SOFT_BG, line=c)
        textbox(s, h_,
                x + Inches(0.2), ty + Inches(0.15),
                cw - Inches(0.4), Inches(0.45),
                size=15, font=FONT_HEADER, bold=True, color=c)
        textbox(s, t_,
                x + Inches(0.2), ty + Inches(0.65),
                cw - Inches(0.4), th - Inches(0.7),
                size=12, color=BODY)
    footer(s); slide_number(s, 20, TOTAL)
    speaker(s,
        "Five runs, each changing exactly one variable. Three findings worth "
        "their own discussion. small_model — one twelfth the parameters — "
        "actually beat baseline. On easy tasks, capacity is not the "
        "bottleneck. single_head dropped from 96 to 84 percent with the same "
        "parameter count — multi-head clearly matters. And deep, with twice "
        "the layers, was the worst. Depth is not free, especially with Post-LN "
        "where deeper stacks are harder to optimize.")


def slide_21_sweep_curves(p):
    s = blank(p)
    title(s, "Validation sequence accuracy by run")
    picture(s, str(FIG / "compare_seq_acc.png"),
            Inches(1.0), Inches(1.55),
            width=Inches(11.3))
    textbox(s,
        "small_model converges fastest AND lands highest. deep underperforms despite 2× parameters.",
        Inches(0.6), Inches(6.6), Inches(12.1), Inches(0.4),
        size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s); slide_number(s, 21, TOTAL)
    speaker(s,
        "Same data as the table, plotted as curves. Note how small_model "
        "converges fastest and stays on top. baseline catches up. deep "
        "starts slow and never recovers — Post-LN at depth without "
        "extra warmup. single_head plateaus visibly below the others. "
        "no_label_smoothing tracks baseline closely but is slightly noisier.")


def slide_22_multihead_vs_single(p):
    s = blank(p)
    title(s, "Why multi-head matters: same task, different model")
    # Two images side by side
    img_y = Inches(1.6)
    img_w = Inches(6.0)
    textbox(s, "Baseline — 4 heads",
            Inches(0.6), img_y, Inches(6.0), Inches(0.5),
            size=18, font=FONT_HEADER, bold=True, color=ACCENT)
    picture(s, str(FIG / "attention_cross_baseline.png"),
            Inches(0.6), img_y + Inches(0.55),
            width=img_w)
    textbox(s, "Single head",
            Inches(6.85), img_y, Inches(6.0), Inches(0.5),
            size=18, font=FONT_HEADER, bold=True, color=PRIMARY)
    picture(s, str(FIG / "attention_cross_single_head.png"),
            Inches(6.85), img_y + Inches(0.55),
            width=img_w)
    textbox(s,
        "Same parameter count, same training. Multi-head reaches 96.2% vs single-head 84.4%.",
        Inches(0.6), Inches(6.55), Inches(12.1), Inches(0.4),
        size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s); slide_number(s, 22, TOTAL)
    speaker(s,
        "Look at the heads in the multi-head model: different heads have "
        "specialized on different patterns. Some are sharp anti-diagonals, "
        "others use BOS as an anchor. The single-head model has to fold all "
        "of that into one map, and the result is fuzzier. Same parameter "
        "count, same training data — but the structure of the attention "
        "matters. This is the empirical evidence for the paper's central "
        "claim that multi-head attention helps.")


def slide_23_antidiagonal(p):
    s = blank(p)
    title(s, "The anti-diagonal: model learned to mirror positions")
    picture(s, str(FIG / "attention_cross_baseline.png"),
            Inches(2.5), Inches(1.55),
            width=Inches(8.3))
    textbox(s,
        "Decoder position k attends to encoder position N − k.   "
        "Layer 2 sharpens what Layer 1 only roughly suggests.",
        Inches(0.6), Inches(6.55), Inches(12.1), Inches(0.4),
        size=13, italic=True, color=MUTED, align=PP_ALIGN.CENTER)
    footer(s); slide_number(s, 23, TOTAL)
    speaker(s,
        "Zooming back into the baseline. Look at Layer 2: every head shows a "
        "sharp anti-diagonal. Decoder position k attends to encoder position "
        "N minus k — exactly what a reverse task should look like. Layer 1 is "
        "rougher; the model uses depth to refine the pattern. This is the "
        "kind of plot that makes attention so popular as an interpretability "
        "tool — you can literally see what the model is doing.")


def slide_24_failures(p):
    s = blank(p)
    title(s, "Failure modes & what's changed since 2017")

    # Failure card
    fy = Inches(1.55)
    fh = Inches(2.4)
    card(s, Inches(0.6), fy, Inches(12.1), fh, fill=SOFT_BG, line=ACCENT)
    textbox(s, "Failure mode: duplicate elision",
            Inches(0.85), fy + Inches(0.15),
            Inches(11.6), Inches(0.5),
            size=18, font=FONT_HEADER, bold=True, color=ACCENT)
    textbox(s,
        "When a content token repeats, the model sometimes drops one copy.\n"
        "    target:  < 12  9 15 16 10 15  4  3  3 18 >\n"
        "    output:  < 12  9 15 16 10 15  4  3 18 >          (one '3' dropped)",
        Inches(0.85), fy + Inches(0.7),
        Inches(11.6), Inches(1.6),
        size=14, font=FONT_MONO, color=BODY)

    # Modern variants
    bullets(s, [
        "Pre-LN replaced Post-LN — much more stable at depth (GPT-2 onward).",
        "GELU / SwiGLU replaced ReLU — better gradient flow, slightly higher quality.",
        "RoPE / ALiBi replaced sinusoidal positions — better length extrapolation.",
        "KV caches + Flash-Attention — lower memory and faster generation.",
    ], Inches(0.6), Inches(4.2), Inches(12.1), Inches(2.4),
       size=15, gap=0.3)
    footer(s); slide_number(s, 24, TOTAL)
    speaker(s,
        "Even at 96% sequence accuracy the baseline has a specific failure "
        "mode: when content tokens repeat, the model sometimes drops a copy. "
        "It's a known phenomenon with attention-based seq2seq — repeated "
        "tokens have identical attention patterns, hard to distinguish. As "
        "for what's changed since 2017: Pre-LN replaced Post-LN, "
        "GELU/SwiGLU replaced ReLU, RoPE replaced sinusoidal positions, and "
        "KV caches plus Flash-Attention transformed inference and memory. "
        "But the core architecture — embeddings, attention, FFN, residual + "
        "LN, encoder-decoder — is essentially unchanged.")


def slide_25_conclusion(p):
    s = blank(p)
    title(s, "Takeaways")
    items = [
        ("Pure attention works",
         "Recurrence isn't fundamental — only the structure of attention is. The 2017 paper has aged extraordinarily well."),
        ("The 'small' details matter",
         "Multi-head, √d_k scaling, residuals, LayerNorm, label smoothing — every detail in the paper is load-bearing."),
        ("On easy tasks, smaller can win",
         "Our smallest model beat baseline. Capacity is only the bottleneck when the task actually demands it."),
        ("Code is at: github / your-repo",
         "Heavily commented PyTorch implementation, end-to-end reproducible.")
    ]
    y = Inches(1.55)
    h = Inches(1.15)
    for hdr, txt in items:
        card(s, Inches(0.6), y, Inches(12.1), h, fill=SOFT_BG)
        textbox(s, hdr,
                Inches(0.9), y + Inches(0.15),
                Inches(11.5), Inches(0.5),
                size=17, font=FONT_HEADER, bold=True, color=ACCENT)
        textbox(s, txt,
                Inches(0.9), y + Inches(0.65),
                Inches(11.5), Inches(0.5),
                size=14, color=BODY)
        y += h + Inches(0.08)

    textbox(s, "Thank you — questions?",
            Inches(0.6), Inches(6.7), Inches(12.1), Inches(0.6),
            size=22, font=FONT_HEADER, bold=True, color=PRIMARY,
            align=PP_ALIGN.CENTER)
    slide_number(s, 25, TOTAL)
    speaker(s,
        "Three takeaways. Pure attention works — the 2017 paper has aged "
        "extraordinarily well; the architecture is essentially unchanged. The "
        "small details matter — multi-head, root d_k scaling, residuals, "
        "LayerNorm, label smoothing — every one is load-bearing, and we "
        "demonstrated several of them empirically. And on easy tasks, "
        "smaller can actually win — our smallest model beat baseline. Thanks "
        "for listening — happy to take questions.")


# =========================================================================
# Build
# =========================================================================
def main():
    p = new_pres()
    builders = [
        slide_01_title, slide_02_problem, slide_03_big_idea,
        slide_04_architecture, slide_05_flow,
        slide_06_embeddings, slide_07_pe_math, slide_08_pe_visual,
        slide_09_attention, slide_10_scaling, slide_11_multihead,
        slide_12_ffn, slide_13_residual_ln,
        slide_14_encoder, slide_15_decoder, slide_16_masking,
        slide_17_training, slide_18_task,
        slide_19_baseline, slide_20_sweep_table, slide_21_sweep_curves,
        slide_22_multihead_vs_single, slide_23_antidiagonal,
        slide_24_failures, slide_25_conclusion,
    ]
    for build in builders:
        build(p)

    out = Path("presentation/slides.pptx")
    out.parent.mkdir(parents=True, exist_ok=True)
    p.save(str(out))
    print(f"Built {len(builders)} slides -> {out}")


if __name__ == "__main__":
    main()
