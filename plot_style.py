"""Shared font sizes so every figure prints with the same, legible text.

Figures are placed in the thesis at the A4 text width (21 cm minus 2.5 cm
margins). A figure wider than that is shrunk on the page, so its fonts are
enlarged by the same factor and print at PRINT_FONT_PT.
"""

A4_TEXT_WIDTH_IN = 16.0 / 2.54
PRINT_FONT_PT = {"title": 12.0, "label": 11.0, "ticks": 10.0}


def font_scale(fig_width_in: float) -> float:
    return max(fig_width_in / A4_TEXT_WIDTH_IN, 1.0)


def print_fonts(fig_width_in: float) -> dict[str, float]:
    scale = font_scale(fig_width_in)
    return {key: size * scale for key, size in PRINT_FONT_PT.items()}


def apply_print_fonts(fig) -> dict[str, float]:
    """Set every text element of ``fig`` to the shared print sizes.

    Titles use "title"; axis and colorbar labels, legend titles and table
    cells use "label"; tick labels, legend entries and annotations use "ticks".
    Call it after the figure is built and before tight_layout/savefig.
    """
    font = print_fonts(fig.get_figwidth())

    suptitle = getattr(fig, "_suptitle", None)
    if suptitle is not None:
        suptitle.set_fontsize(font["title"])
    for text in fig.texts:
        text.set_fontsize(font["ticks"])
    for legend in fig.legends:
        _style_legend(legend, font)

    for ax in fig.get_axes():
        for title in (ax.title, ax._left_title, ax._right_title):
            title.set_fontsize(font["title"])
        ax.xaxis.label.set_fontsize(font["label"])
        ax.yaxis.label.set_fontsize(font["label"])
        ax.tick_params(axis="both", which="both", labelsize=font["ticks"])
        ax.xaxis.get_offset_text().set_fontsize(font["ticks"])
        ax.yaxis.get_offset_text().set_fontsize(font["ticks"])
        for text in ax.texts:
            text.set_fontsize(font["ticks"])
        for table in ax.tables:
            table.auto_set_font_size(False)
            table.set_fontsize(font["label"])
        legend = ax.get_legend()
        if legend is not None:
            _style_legend(legend, font)

    return font


def _style_legend(legend, font) -> None:
    for text in legend.get_texts():
        text.set_fontsize(font["ticks"])
    legend.get_title().set_fontsize(font["label"])
