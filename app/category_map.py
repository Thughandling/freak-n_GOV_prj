"""72개 카테고리 상태 지도 SVG 렌더링.

원본 POC의 QGIS 지도 이미지 자리를 대신한다. 행 = 12대 이슈, 열 = 6대 목표로
제안서 12쪽 72칸 상태 지도와 같은 방향을 쓴다.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field

from data_access import GOALS, ISSUES

FONT = "Pretendard GOV, PretendardGOV, Malgun Gothic, sans-serif"
# 축 머리(6대 목표·12대 이슈)는 안쪽 카테고리 칸의 상태색(남색·청회색·연회색)과 다른 하늘색 박스로 구분
HEADER_FILL = "#3CB0E4"
HEADER_TEXT = "#FFFFFF"
HEADER_HIGHLIGHT = "#8a5c00"
CORNER_TEXT = "#58616a"
GOAL_LINES = {
    "복지": ["복지"],
    "매력": ["매력"],
    "사회적 통합": ["사회적 통합"],
    "환경보전 및 개선": ["환경보전 및", "개선"],
    "책임있는 자원 사용": ["책임있는", "자원 사용"],
    "회복력": ["회복력"],
}
GOAL_SHORT = {
    "복지": "복지",
    "매력": "매력",
    "사회적 통합": "사회통합",
    "환경보전 및 개선": "환경보전",
    "책임있는 자원 사용": "자원사용",
    "회복력": "회복력",
}


@dataclass
class Cell:
    fill: str
    text: str = ""
    text_color: str = "#131416"
    lines: list[str] = field(default_factory=list)


def _esc(value: object) -> str:
    return html.escape(str(value))


def _text(x: float, y: float, value: str, size: int, color: str, anchor: str = "middle", weight: int = 500) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" dominant-baseline="middle">{_esc(value)}</text>'
    )


def _svg(width: int, height: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>' + "".join(body) + "</svg>"
    )


def full_map_svg(
    cells: dict[tuple[str, str], Cell],
    outlines: dict[tuple[str, str], tuple[str, int]] | None = None,
    highlight_goal: str | None = None,
    highlight_issue: str | None = None,
    goal_notes: dict[str, str] | None = None,
    issue_notes: dict[str, str] | None = None,
) -> str:
    """6대 목표(열) × 12대 이슈(행) 전체 지도. goal_notes·issue_notes를 주면 머리 박스에 요약(예: 충족 9/12)을 덧붙인다."""
    outlines = outlines or {}
    goal_notes, issue_notes = goal_notes or {}, issue_notes or {}
    width, left, top, right = 1200, 250, 80, 14
    cell_w = (width - left - right) / len(GOALS)
    cell_h = 54
    height = int(top + cell_h * len(ISSUES) + 16)
    body: list[str] = []
    head_x, head_w = 8, left - 14  # 12대 이슈 머리 박스(왼쪽 열)
    body.append(_text(head_x + head_w / 2, 8 + (top - 14) / 2 - 10, "6대 목표 →", 15, CORNER_TEXT, weight=700))
    body.append(_text(head_x + head_w / 2, 8 + (top - 14) / 2 + 12, "12대 이슈 ↓", 15, CORNER_TEXT, weight=700))
    for j, goal in enumerate(GOALS):
        x = left + j * cell_w
        fill = HEADER_HIGHLIGHT if goal == highlight_goal else HEADER_FILL
        body.append(f'<g class="cm-goal" data-goal="{_esc(goal)}">')
        body.append(f'<rect x="{x + 2:.1f}" y="8" width="{cell_w - 4:.1f}" height="{top - 14}" rx="6" fill="{fill}"/>')
        lines = GOAL_LINES[goal]
        note = goal_notes.get(goal)
        if note:  # 이름은 한 줄로 줄이고 아래에 요약
            body.append(_text(x + cell_w / 2, 8 + (top - 14) / 2 - 11, " ".join(lines), 15 if len(lines) > 1 else 17, HEADER_TEXT, weight=700))
            body.append(_text(x + cell_w / 2, 8 + (top - 14) / 2 + 13, note, 14, HEADER_TEXT, weight=500))
        else:
            for k, line in enumerate(lines):
                y = 8 + (top - 14) / 2 + (k - (len(lines) - 1) / 2) * 20
                body.append(_text(x + cell_w / 2, y, line, 17, HEADER_TEXT, weight=700))
        body.append("</g>")
    for i, issue in enumerate(ISSUES):
        y = top + i * cell_h
        fill = HEADER_HIGHLIGHT if issue == highlight_issue else HEADER_FILL
        # 이슈 머리를 누르면 해당 이슈 확대 화면으로 이동(화면 쪽에서 처리)
        body.append(f'<g class="cm-issue" data-issue="{_esc(issue)}">')
        body.append(f'<rect x="{head_x:.1f}" y="{y + 2:.1f}" width="{head_w:.1f}" height="{cell_h - 4}" rx="6" fill="{fill}"/>')
        note = issue_notes.get(issue)
        if note:
            body.append(_text(head_x + 12, y + cell_h / 2, issue, 16, HEADER_TEXT, anchor="start", weight=700))
            body.append(_text(head_x + head_w - 10, y + cell_h / 2, note, 14, HEADER_TEXT, anchor="end", weight=500))
        else:
            body.append(_text(head_x + head_w / 2, y + cell_h / 2, issue, 17, HEADER_TEXT, weight=700))
        body.append("</g>")
        for j, goal in enumerate(GOALS):
            x = left + j * cell_w
            cell = cells.get((goal, issue), Cell("#FFFFFF"))
            # 카테고리 칸을 누르면 해당 카테고리 조회(화면 쪽에서 처리)
            body.append(f'<g class="cm-cell" data-cell="{_esc(goal)}|{_esc(issue)}">')
            body.append(
                f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{cell_w - 4:.1f}" height="{cell_h - 4}" rx="6" '
                f'fill="{cell.fill}" stroke="#FFFFFF" stroke-width="1"/>'
            )
            if cell.text:
                body.append(_text(x + cell_w / 2, y + cell_h / 2, cell.text, 17, cell.text_color, weight=700))
            body.append("</g>")
    for (goal, issue), (color, stroke) in outlines.items():
        if goal not in GOALS or issue not in ISSUES:
            continue
        x = left + GOALS.index(goal) * cell_w
        y = top + ISSUES.index(issue) * cell_h
        body.append(
            f'<rect x="{x + 3:.1f}" y="{y + 3:.1f}" width="{cell_w - 6:.1f}" height="{cell_h - 6}" rx="6" '
            f'fill="none" stroke="{color}" stroke-width="{stroke}" pointer-events="none"/>'
        )
    return _svg(width, height, body)


def issue_zoom_svg(
    issue: str,
    cells: dict[str, Cell],
    outlines: dict[str, tuple[str, int]] | None = None,
    subtitle: str = "",
) -> str:
    """선택한 12대 이슈의 6개 카테고리를 확대한 카드 지도."""
    outlines = outlines or {}
    width, height, pad, gap, top = 1200, 760, 24, 20, 84
    card_w = (width - pad * 2 - gap * 2) / 3
    card_h = (height - top - pad - gap) / 2
    body = [
        _text(pad, 34, f"{issue} · 6대 목표별 확대", 28, "#1c589c", "start", 700),
        _text(pad, 66, subtitle, 17, "#58616a", "start", 500) if subtitle else "",
    ]
    for index, goal in enumerate(GOALS):
        col, row = index % 3, index // 3
        x = pad + col * (card_w + gap)
        y = top + row * (card_h + gap)
        cell = cells.get(goal, Cell("#FFFFFF"))
        color, stroke = outlines.get(goal, ("#d6e0eb", 2))
        body.append(f'<g class="cm-cell" data-cell="{_esc(goal)}|{_esc(issue)}">')
        body.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{card_w:.1f}" height="{card_h:.1f}" rx="12" fill="{cell.fill}" '
            f'stroke="{color}" stroke-width="{stroke}"/>'
        )
        body.append(_text(x + 22, y + 38, goal, 25, cell.text_color, "start", 700))
        body.append(_text(x + 22, y + 88, cell.text, 34, cell.text_color, "start", 700))
        for k, line in enumerate(cell.lines[:6]):
            body.append(_text(x + 22, y + 136 + k * 29, line, 18, cell.text_color, "start", 500))
        body.append("</g>")
    return _svg(width, height, body)


def city_grid_svg(
    city_cells: dict[str, dict[tuple[str, str], Cell]],
    city_titles: dict[str, str],
    outlines: dict[tuple[str, str, str], tuple[str, int]] | None = None,
) -> str:
    """4개 시 72개 카테고리 상태 지도를 2 × 2로 비교."""
    outlines = outlines or {}
    width, height = 1200, 980
    quad_w, quad_h = width / 2, height / 2
    label_w, head_h, cell_w, cell_h = 150, 30, 70, 30
    body: list[str] = []
    for index, city in enumerate(city_cells):
        qx = (index % 2) * quad_w
        qy = (index // 2) * quad_h
        body.append(_text(qx + 24, qy + 30, city_titles.get(city, city), 22, "#1c589c", "start", 700))
        gx, gy = qx + label_w, qy + 56
        for j, goal in enumerate(GOALS):
            x = gx + j * cell_w
            body.append(f'<rect x="{x + 1:.1f}" y="{gy:.1f}" width="{cell_w - 2}" height="{head_h - 4}" rx="4" fill="{HEADER_FILL}"/>')
            body.append(_text(x + cell_w / 2, gy + (head_h - 4) / 2, GOAL_SHORT[goal], 13, HEADER_TEXT, weight=700))
        for i, issue in enumerate(ISSUES):
            y = gy + head_h + i * cell_h
            body.append(f'<g class="cm-issue" data-issue="{_esc(issue)}">')
            body.append(f'<rect x="{qx + 14:.1f}" y="{y + 1:.1f}" width="{gx - qx - 18:.1f}" height="{cell_h - 2}" rx="3" fill="{HEADER_FILL}"/>')
            body.append(_text(qx + 14 + (gx - qx - 18) / 2, y + cell_h / 2, issue, 12, HEADER_TEXT, weight=700))
            body.append("</g>")
            for j, goal in enumerate(GOALS):
                x = gx + j * cell_w
                cell = city_cells[city].get((goal, issue), Cell("#FFFFFF"))
                body.append(f'<g class="cm-cell" data-cell="{_esc(city)}|{_esc(goal)}|{_esc(issue)}">')
                body.append(
                    f'<rect x="{x + 1:.1f}" y="{y + 1:.1f}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" '
                    f'fill="{cell.fill}" stroke="#FFFFFF" stroke-width="1"/>'
                )
                body.append("</g>")
                key = (city, goal, issue)
                if key in outlines:
                    color, stroke = outlines[key]
                    body.append(
                        f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{cell_w - 4}" height="{cell_h - 4}" rx="3" '
                        f'fill="none" stroke="{color}" stroke-width="{stroke}" pointer-events="none"/>'
                    )
    return _svg(width, height, body)
