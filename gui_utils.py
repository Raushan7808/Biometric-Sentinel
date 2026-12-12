"""
gui_utils.py - Modern UI & HUD Drawing Utilities for OpenCV
Draws futuristic corner brackets, modern badges, progress bars,
status banners, and real-time biometric metrics.
"""

import cv2
import numpy as np


class UITheme:
    COLOR_REAL = (60, 215, 80)       # Vibrant Emerald Green
    COLOR_REAL_UNKNOWN = (0, 215, 255) # Bright Amber / Gold
    COLOR_SPOOF = (40, 40, 235)       # Crimson Red
    COLOR_BG_DARK = (20, 20, 25)      # Charcoal / Dark Grey
    COLOR_WHITE = (250, 250, 250)
    COLOR_GRAY = (140, 140, 140)
    COLOR_BLUE = (255, 160, 40)       # Cyan Blue


def draw_corner_rect(frame: np.ndarray, bbox: list, color: tuple, thickness: int = 2, corner_len: int = 25):
    """Draws a sleek modern bounding box with reinforced corner brackets."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w = x2 - x1
    h = y2 - y1
    c_len = min(corner_len, w // 4, h // 4)

    # Base rectangle outline (thin/translucent effect)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    # Top-Left corner
    cv2.line(frame, (x1, y1), (x1 + c_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + c_len), color, thickness, cv2.LINE_AA)

    # Top-Right corner
    cv2.line(frame, (x2, y1), (x2 - c_len, y1), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + c_len), color, thickness, cv2.LINE_AA)

    # Bottom-Left corner
    cv2.line(frame, (x1, y2), (x1 + c_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - c_len), color, thickness, cv2.LINE_AA)

    # Bottom-Right corner
    cv2.line(frame, (x2, y2), (x2 - c_len, y2), color, thickness, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - c_len), color, thickness, cv2.LINE_AA)


def draw_badge(frame: np.ndarray, text: str, pos: tuple, bg_color: tuple, text_color: tuple = (255, 255, 255), scale: float = 0.55):
    """Draws a clean filled pill badge with crisp text."""
    x, y = pos
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)

    pad_x, pad_y = 8, 5
    box_x1 = x
    box_y1 = y - th - pad_y * 2
    box_x2 = x + tw + pad_x * 2
    box_y2 = y

    # Clamp coordinates to frame
    h_img, w_img = frame.shape[:2]
    box_x1 = max(0, box_x1)
    box_y1 = max(0, box_y1)
    box_x2 = min(w_img - 1, box_x2)
    box_y2 = min(h_img - 1, box_y2)

    # Draw background box
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), bg_color, -1)
    # Border
    cv2.rectangle(frame, (box_x1, box_y1), (box_x2, box_y2), (255, 255, 255), 1, cv2.LINE_AA)

    # Draw text
    text_x = box_x1 + pad_x
    text_y = box_y2 - pad_y
    cv2.putText(frame, text, (text_x, text_y), font, scale, text_color, 1, cv2.LINE_AA)


def draw_progress_bar(frame: np.ndarray, x: int, y: int, width: int, height: int, percent: float, color: tuple):
    """Draws a mini horizontal status progress bar."""
    percent = max(0.0, min(1.0, percent))
    # Background bar
    cv2.rectangle(frame, (x, y), (x + width, y + height), (40, 40, 40), -1)
    # Filled bar
    fill_w = int(width * percent)
    if fill_w > 0:
        cv2.rectangle(frame, (x, y), (x + fill_w, y + height), color, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + width, y + height), (180, 180, 180), 1, cv2.LINE_AA)


def draw_top_hud(frame: np.ndarray, fps: float, face_count: int, registered_count: int):
    """Draws top information banner."""
    w = frame.shape[1]
    # Header bar
    cv2.rectangle(frame, (0, 0), (w, 42), UITheme.COLOR_BG_DARK, -1)
    cv2.line(frame, (0, 42), (w, 42), (70, 70, 80), 1)

    font = cv2.FONT_HERSHEY_DUPLEX
    # Title
    cv2.putText(frame, "AI ANTI-SPOOF & FACE RECOGNITION", (14, 28), font, 0.65, UITheme.COLOR_WHITE, 1, cv2.LINE_AA)

    # Stats on right
    stats_str = f"FPS: {fps:.1f}  |  Faces: {face_count}  |  Registered DB: {registered_count}"
    (tw, th), _ = cv2.getTextSize(stats_str, font, 0.48, 1)
    cv2.putText(frame, stats_str, (w - tw - 16, 27), font, 0.48, (200, 200, 200), 1, cv2.LINE_AA)


def draw_bottom_hud(frame: np.ndarray):
    """Draws bottom keyboard shortcuts guide."""
    h, w = frame.shape[:2]
    y_start = h - 34
    cv2.rectangle(frame, (0, y_start), (w, h), UITheme.COLOR_BG_DARK, -1)
    cv2.line(frame, (0, y_start), (w, y_start), (70, 70, 80), 1)

    font = cv2.FONT_HERSHEY_DUPLEX
    guide_text = "[R] Register Face    [D] Toggle Debug HUD    [S] Save Snapshot    [Q] Quit"
    cv2.putText(frame, guide_text, (16, h - 11), font, 0.46, (180, 190, 200), 1, cv2.LINE_AA)


def draw_face_annotations(frame: np.ndarray, bbox: list, spoof_res, match_res, show_debug: bool = False):
    """
    Renders bounding box, liveness status, identity, confidence bar, and debug stats.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    box_w = x2 - x1

    # Choose color scheme based on anti-spoofing and match
    roll_tag = f" [Roll: {match_res.roll_no}]" if getattr(match_res, "roll_no", "") else ""
    if spoof_res.is_real:
        if match_res.is_known:
            main_color = UITheme.COLOR_REAL
            title_text = f"REAL: {match_res.name}{roll_tag}"
            sub_text = f"Match: {match_res.confidence_percent}% | Live: {int(spoof_res.real_score * 100)}%"
        else:
            main_color = UITheme.COLOR_REAL_UNKNOWN
            title_text = "REAL PERSON (Unknown)"
            sub_text = f"Live: {int(spoof_res.real_score * 100)}% (Press R to save)"
    else:
        main_color = UITheme.COLOR_SPOOF
        who_spoofed = f"{match_res.name}{roll_tag}" if match_res.is_known else "Unknown"
        title_text = f"! SPOOF ({who_spoofed})"
        sub_text = f"{spoof_res.spoof_type} | {int(spoof_res.confidence * 100)}% (BLOCKED)"

    # Draw futuristic corners
    draw_corner_rect(frame, bbox, main_color, thickness=2, corner_len=22)

    # Draw badges above or below bounding box
    badge_y = max(y1 - 8, 48)
    draw_badge(frame, title_text, (x1, badge_y), main_color, text_color=UITheme.COLOR_WHITE, scale=0.55)

    # Sub-badge with details
    sub_y = y2 + 20
    draw_badge(frame, sub_text, (x1, sub_y), UITheme.COLOR_BG_DARK, text_color=main_color, scale=0.45)

    # Progress bar below sub-badge
    bar_width = max(80, min(160, box_w))
    bar_y = sub_y + 8
    draw_progress_bar(frame, x1, bar_y, bar_width, 6, spoof_res.real_score, main_color)

    # Debug details if toggled
    if show_debug and hasattr(spoof_res, 'details') and spoof_res.details:
        d = spoof_res.details
        debug_lines = [
            f"Real: {d.get('p_real', 0):.2f}",
            f"Print: {d.get('p_print', 0):.2f}",
            f"Screen: {d.get('p_screen', 0):.2f}",
            f"Moire: {d.get('moire_ratio', 0):.2f}"
        ]
        start_dy = y1 + 18
        for line in debug_lines:
            cv2.putText(frame, line, (x2 + 8, start_dy), cv2.FONT_HERSHEY_PLAIN, 0.85, (220, 220, 220), 1, cv2.LINE_AA)
            start_dy += 15
