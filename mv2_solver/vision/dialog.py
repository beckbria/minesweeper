"""End-of-level modal dialog and solved-state detection."""

from __future__ import annotations

from PIL import Image

from mv2_solver.models import DialogInfo, DialogKind, Rect
from mv2_solver.vision.glyphs import find_text_lines, recognize_hud_line


def is_next_button_yellow(im: Image.Image) -> bool:
    """Detect whether the top-right `>>` Next Level button is highlighted yellow."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    x0, y0 = int(w * 0.76), int(h * 0.01)
    x1, y1 = int(w * 0.89), int(h * 0.15)
    crop = rgb.crop((x0, y0, x1, y1))
    raw = crop.tobytes()
    yellow = 0
    for i in range(0, len(raw), 3):
        r, g, b = raw[i], raw[i + 1], raw[i + 2]
        if r > 180 and g > 180 and b < 60:
            yellow += 1
    area_ratio = yellow / max(1, w * h)
    return area_ratio > 0.0003


def _is_modal_bg(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return 32 <= r <= 62 and 32 <= g <= 62 and 32 <= b <= 62 and abs(r - g) < 8 and abs(g - b) < 8


def _find_modal_rect(im: Image.Image) -> Rect | None:
    rgb = im.convert("RGB")
    w, h = rgb.size
    # Sample multiple non-text points inside the standard modal footprint
    samples = [
        rgb.getpixel((int(w * 0.15), int(h * 0.18))),
        rgb.getpixel((int(w * 0.80), int(h * 0.25))),
        rgb.getpixel((int(w * 0.15), int(h * 0.65))),
        rgb.getpixel((int(w * 0.80), int(h * 0.65))),
    ]
    if sum(1 for s in samples if _is_modal_bg(s)) < 3:
        return None

    gray = rgb.convert("L")
    data = gray.tobytes()
    # Find top & bottom medium-gray modal border lines spanning > 70% width
    top_y = -1
    for y in range(int(h * 0.10), int(h * 0.24)):
        row = data[y * w : (y + 1) * w]
        if sum(1 for v in row if 110 <= v <= 175) > w * 0.70:
            top_y = y
            break
    bot_y = -1
    for y in range(int(h * 0.90), int(h * 0.76), -1):
        row = data[y * w : (y + 1) * w]
        if sum(1 for v in row if 110 <= v <= 175) > w * 0.70:
            bot_y = y
            break
    if top_y < 0 or bot_y <= top_y:
        return None

    # Find left & right borders
    left_x = -1
    span = bot_y - top_y + 1
    for x in range(int(w * 0.03), int(w * 0.16)):
        cnt = sum(1 for y in range(top_y, bot_y + 1) if 110 <= data[y * w + x] <= 175)
        if cnt > span * 0.70:
            left_x = x
            break
    right_x = -1
    for x in range(int(w * 0.97), int(w * 0.84), -1):
        cnt = sum(1 for y in range(top_y, bot_y + 1) if 110 <= data[y * w + x] <= 175)
        if cnt > span * 0.70:
            right_x = x
            break
    if left_x < 0 or right_x <= left_x:
        return None
    return Rect(left_x, top_y, right_x - left_x, bot_y - top_y)


def _find_modal_buttons(gray: Image.Image, modal: Rect) -> list[Rect]:
    """Detect solid gray button rectangles along the bottom of the modal dialog."""
    w, h = gray.size
    data = gray.tobytes()
    y_lo = int(modal.y + modal.h * 0.855)
    y_hi = int(modal.y + modal.h * 0.945)
    x_lo = int(modal.x + modal.w * 0.05)
    x_hi = int(modal.x + modal.w * 0.99)

    # Modal background is ~45; button fill is ~88 and button text (incl. AA) is 88..255.
    col_fill: list[bool] = []
    scan_h = max(1, y_hi - y_lo)
    for x in range(x_lo, x_hi):
        cnt = 0
        for y in range(y_lo, y_hi):
            if data[y * w + x] >= 72:
                cnt += 1
        col_fill.append(cnt >= scan_h * 0.75)

    min_btn_w = max(25, int(modal.w * 0.09))
    vy_lo = int(modal.y + modal.h * 0.83)
    vy_hi = min(h, int(modal.y + modal.h * 0.97))
    buttons: list[Rect] = []
    start = -1
    for i in range(len(col_fill) + 1):
        on = i < len(col_fill) and col_fill[i]
        if on and start == -1:
            start = i
        elif not on and start != -1:
            bw = i - start
            if bw >= min_btn_w:
                bx0 = x_lo + start
                bx1 = x_lo + i
                probe_x = bx0 + max(2, bw // 10)
                by0, by1 = -1, -1
                for y in range(vy_lo, vy_hi):
                    if data[y * w + probe_x] >= 72:
                        if by0 < 0:
                            by0 = y
                        by1 = y + 1
                    elif by0 >= 0:
                        # Stop at end of button's first contiguous vertical run
                        break
                if by0 >= 0 and by1 > by0:
                    buttons.append(Rect(bx0, by0, bx1 - bx0, by1 - by0))
            start = -1
    return buttons


def detect_dialog(im: Image.Image) -> tuple[DialogInfo, bool]:
    """Detect modal dialog (Failure / Perfect clear) and yellow Next button state."""
    yellow_next = is_next_button_yellow(im)
    modal = _find_modal_rect(im)
    if modal is None:
        return DialogInfo(kind=DialogKind.NONE), yellow_next

    gray = im.convert("L")
    # Extract white header text lines inside the upper/middle portion of the modal
    hx0 = int(modal.x + modal.w * 0.03)
    hy0 = int(modal.y + modal.h * 0.05)
    hx1 = int(modal.x + modal.w * 0.88)
    hy1 = int(modal.y + modal.h * 0.72)
    header_crop = gray.crop((hx0, hy0, hx1, hy1))
    lines = find_text_lines(header_crop, thresh=185)

    recognized_lines: list[str] = []
    for ly0, ly1 in lines:
        line_im = header_crop.crop((0, ly0, header_crop.size[0], ly1))
        txt = recognize_hud_line(line_im, do_strip=False, thresh=110)
        if txt:
            recognized_lines.append(txt)

    header_text = recognized_lines[0] if recognized_lines else ""
    joined_lower = " ".join(recognized_lines).lower()
    raw_buttons = _find_modal_buttons(gray, modal)

    kind = DialogKind.NONE
    if any(k in joined_lower for k in ("perfect", "clear")):
        kind = DialogKind.PERFECT_CLEAR
    elif any(k in joined_lower for k in ("clicked", "mine", "undo", "mistake")):
        kind = DialogKind.FAILURE
    elif yellow_next and len(lines) == 1 and len(raw_buttons) == 3:
        kind = DialogKind.PERFECT_CLEAR
    elif not yellow_next and len(lines) >= 2:
        kind = DialogKind.FAILURE
    elif yellow_next:
        kind = DialogKind.PERFECT_CLEAR
    else:
        kind = DialogKind.FAILURE

    buttons: dict[str, Rect] = {}
    if kind == DialogKind.PERFECT_CLEAR:
        labels = ["Next Level", "Restart", "Back"]
    else:
        labels = ["Why?", "Hint", "Restart", "Undo"]

    if len(raw_buttons) == len(labels):
        for label, rect in zip(labels, raw_buttons):
            buttons[label] = rect
    else:
        # Store indexed fallback if exact count differed
        for idx, rect in enumerate(raw_buttons):
            buttons[f"button_{idx}"] = rect

    return (
        DialogInfo(
            kind=kind,
            header_text=header_text,
            modal_rect=modal,
            buttons=buttons,
        ),
        yellow_next,
    )
