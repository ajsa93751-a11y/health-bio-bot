import logging
import math
import os
import tempfile
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

_FONT_REG  = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

NAVY       = colors.HexColor("#1A365D")
RED        = colors.HexColor("#E53E3E")
ORANGE     = colors.HexColor("#DD6B20")
GREEN      = colors.HexColor("#276749")
LIGHT_RED  = colors.HexColor("#FFF5F5")
LIGHT_BLUE = colors.HexColor("#EBF8FF")
LIGHT_ORG  = colors.HexColor("#FFFAF0")


def _register_fonts() -> bool:
    try:
        pdfmetrics.registerFont(TTFont("DV", _FONT_REG))
        pdfmetrics.registerFont(TTFont("DV-Bold", _FONT_BOLD))
        return True
    except Exception as exc:
        logger.warning("DejaVu font registration failed: %s", exc)
        return False


_fonts_ok = _register_fonts()
_REG  = "DV"      if _fonts_ok else "Helvetica"
_BOLD = "DV-Bold" if _fonts_ok else "Helvetica-Bold"


def _p(name: str, font: str = _REG, size: float = 8.5, leading: float = 12,
       color=colors.black, **kw) -> ParagraphStyle:
    return ParagraphStyle(name, fontName=font, fontSize=size,
                          leading=leading, textColor=color, **kw)


def _status_cell(text: str, risk: bool, warn: bool = False) -> tuple:
    """Returns (Paragraph, style_name) for status cells."""
    if risk:
        return Paragraph(text, _p("RC", _BOLD, 8, 11, RED))
    if warn:
        return Paragraph(text, _p("WC", _BOLD, 8, 11, ORANGE))
    return Paragraph(text, _p("NC", _REG, 8, 11, GREEN))


def _pct(val: float) -> str:
    return f"{val * 100:.0f}%"


class VocalHealthPDFGenerator:
    """Generates a clinical-style PDF acoustic screening report."""

    def generate(
        self,
        user_id: int,
        praat_result: dict,
        baseline_features: dict,
        ethno_group: str = "стандартная",
    ) -> str:
        """
        Build the PDF and return its temp-file path.
        Caller is responsible for deleting the file after sending.
        """
        tmp = tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False, prefix=f"vocal_{user_id}_"
        )
        path = tmp.name
        tmp.close()
        try:
            self._build(path, user_id, praat_result, baseline_features, ethno_group)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path

    def generate_voice_summary(
        self,
        user_id: int,
        report: dict,
        ethno_group: str = "стандартная",
    ) -> str:
        """Build a non-clinical PDF when the long-form acoustic screen was not run."""
        tmp = tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False, prefix=f"voice_summary_{user_id}_"
        )
        path = tmp.name
        tmp.close()
        try:
            self._build_voice_summary(path, user_id, report, ethno_group)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return path

    def _build_voice_summary(
        self,
        path: str,
        user_id: int,
        report: dict,
        ethno_group: str,
    ) -> None:
        doc = SimpleDocTemplate(
            path,
            pagesize=A4,
            rightMargin=15 * mm,
            leftMargin=15 * mm,
            topMargin=14 * mm,
            bottomMargin=14 * mm,
        )
        title_s = _p("VST", _BOLD, 14, 18, NAVY, alignment=1)
        sub_s = _p("VSS", _REG, 8, 11, colors.gray, alignment=1)
        section_s = _p("VSH", _BOLD, 10, 13, colors.white, backColor=NAVY, borderPad=4)
        body_s = _p("VSB", _REG, 9, 13)
        small_s = _p("VSM", _REG, 7.5, 11, colors.HexColor("#555555"))
        cell_s = _p("VSC", _REG, 8.5, 11)
        head_s = _p("VSHC", _BOLD, 8.5, 11, colors.white)

        def safe_paragraph(value: object, limit: int = 12000) -> Paragraph:
            text = escape(str(value or "—")[:limit]).replace("\n", "<br/>")
            return Paragraph(text, body_s)

        biomarkers = report.get("biomarkers") or {}
        emotion = report.get("emotion_prediction") or {}
        emotion_label = (
            str(emotion.get("emotion_ru") or "не определена")
            if emotion.get("available")
            else "не определена"
        )
        confidence = emotion.get("confidence")
        emotion_value = (
            f"{emotion_label} ({confidence:.0f}% уверенности)"
            if isinstance(confidence, (int, float)) and math.isfinite(confidence)
            else emotion_label
        )

        metric_rows = [[
            Paragraph("Показатель", head_s),
            Paragraph("Значение", head_s),
        ]]
        for label, key in (
            ("Уровень стресса", "stress_index"),
            ("Энергия голоса", "vocal_energy"),
            ("Утомляемость", "fatigue_index"),
            ("Ясность артикуляции", "articulation_clarity"),
        ):
            value = biomarkers.get(key)
            try:
                numeric_value = float(value)
                value_text = (
                    f"{numeric_value:.0f}%"
                    if math.isfinite(numeric_value)
                    else "не оценено"
                )
            except (TypeError, ValueError):
                value_text = "не оценено"
            metric_rows.append([
                Paragraph(escape(label), cell_s),
                Paragraph(escape(value_text), cell_s),
            ])

        story = [
            Paragraph("ОТЧЁТ ПО ГОЛОСОВОМУ АНАЛИЗУ", title_s),
            Paragraph(
                f"Дата: {datetime.now().strftime('%d.%m.%Y %H:%M')} "
                f"| Этно-группа профиля: {escape(ethno_group)}",
                sub_s,
            ),
            Spacer(1, 5 * mm),
            Paragraph("Краткий результат", section_s),
            Spacer(1, 2 * mm),
            Paragraph(f"Предполагаемая эмоция: {escape(emotion_value)}", body_s),
            Spacer(1, 3 * mm),
            Table(
                metric_rows,
                colWidths=[95 * mm, 80 * mm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BLUE]),
                    ("BOX", (0, 0), (-1, -1), 0.6, NAVY),
                    ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E0")),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]),
            ),
            Spacer(1, 5 * mm),
            Paragraph("Распознанный текст", section_s),
            Spacer(1, 2 * mm),
            safe_paragraph(report.get("transcript", "")),
            Spacer(1, 5 * mm),
            Paragraph("Текстовый анализ", section_s),
            Spacer(1, 2 * mm),
            safe_paragraph(report.get("analysis_text", "")),
            Spacer(1, 5 * mm),
            Paragraph(
                "Важно: это автоматизированная оценка, а не медицинский диагноз. "
                "Клинический акустический скрининг в этом отчёте не выполнялся; "
                "его показатели не подменяются нулевыми значениями.",
                small_s,
            ),
            Spacer(1, 3 * mm),
            Paragraph(f"Идентификатор пользователя: {user_id}", small_s),
        ]
        doc.build(story)

    def _build(
        self,
        path: str,
        user_id: int,
        pr: dict,
        baseline: dict,
        ethno_group: str,
    ) -> None:
        doc = SimpleDocTemplate(
            path, pagesize=A4,
            rightMargin=15*mm, leftMargin=15*mm,
            topMargin=12*mm, bottomMargin=12*mm,
        )

        # ── Styles ──────────────────────────────────────────────────────────
        title_s  = _p("T",   _BOLD, 13, 16, NAVY, alignment=1)
        sub_s    = _p("S",   _REG,   8, 11, colors.gray, alignment=1)
        hcell_s  = _p("HC",  _BOLD,  8, 11, colors.white)
        cell_s   = _p("C",   _REG,   8, 11)
        rcell_s  = _p("RC",  _BOLD,  8, 11, RED)
        wcell_s  = _p("WC",  _BOLD,  8, 11, ORANGE)
        gcell_s  = _p("GC",  _REG,   8, 11, GREEN)
        body_s   = _p("B",   _REG, 8.5, 12)
        disc_s   = _p("D",   _REG, 7.5, 11, colors.HexColor("#444444"))
        foot_s   = _p("F",   _REG, 7.5, 11, colors.HexColor("#555555"))
        sec_s    = _p("SH",  _BOLD,  9, 12, colors.white,
                       backColor=NAVY, borderPad=4)
        tiny_s   = _p("TY",  _REG, 6.5,  9, colors.gray, alignment=1)
        label_s  = _p("LB",  _BOLD, 8.5, 12, NAVY)

        # ── Extract metrics ──────────────────────────────────────────────────
        now        = datetime.now().strftime("%d.%m.%Y %H:%M")
        triage     = pr.get("triage_applied", {})
        age        = triage.get("age", "—")
        sore       = triage.get("has_sore_throat", False)
        smoking    = triage.get("is_smoking", False)

        hnr        = pr.get("hnr_value_db", 0.0)
        jitter_n   = round(pr.get("jitter",   0.0), 4)
        shimmer_n  = round(pr.get("shimmer",  0.0), 4)
        jitter_b   = round(baseline.get("jitter",  0.0), 4)
        shimmer_b  = round(baseline.get("shimmer", 0.0), 4)
        snr        = pr.get("snr_db", "—")
        stress     = pr.get("stress_score_out_of_10", 0)

        # Parkinson multi-signal
        park_risk      = pr.get("parkinson_risk", False)
        park_confirmed = pr.get("parkinson_confirmed", False)
        park_prob      = pr.get("parkinson_probability", 0.0)
        park_signals   = pr.get("parkinson_signals_fired", 0)
        park_status    = pr.get("parkinson_assessment_status", "assessed")
        park_band      = pr.get("parkinson_band_ratio", 0.0)
        cns_diag       = pr.get("cns_diagnostic", "")
        tremor_type    = pr.get("tremor_type", "unknown")

        # Feature #1 — Amplitude decay
        amp_risk   = pr.get("amplitude_decay_risk", False)
        amp_ratio  = pr.get("amplitude_decay_ratio", 1.0)
        amp_slope  = pr.get("amplitude_decay_slope", 0.0)

        # Feature #2 — Pitch monotonicity
        mono_risk  = pr.get("pitch_monotonicity_risk", False)
        pitch_std  = pr.get("pitch_std_hz")
        voiced_fr  = pr.get("pitch_voiced_fraction", 0.0)

        def _flag(val: float, base: float, pct: float = 30) -> tuple[str, bool]:
            if base and base > 0 and abs(val - base) / base > pct / 100:
                return "Отклонение", True
            return "Норма", False

        story = []

        # ════════════════════════════════════════════════════════════════════
        # HEADER
        # ════════════════════════════════════════════════════════════════════
        story.append(Paragraph("VOCAL HEALTH AI — ПРЕВЕНТИВНЫЙ АКУСТИЧЕСКИЙ СКРИНИНГ", title_s))
        story.append(Paragraph(
            "Система биомаркерного анализа вокального тракта | Учёт этно-группы", sub_s))
        story.append(Paragraph(
            "Алгоритм адаптирован под этнические особенности речи. "
            "Адаптация предварительная; клиническая валидность для конкретных "
            "языковых групп не подтверждена.",
            disc_s,
        ))
        story.append(Spacer(1, 3*mm))

        meta = [
            ["Дата отчёта:",  now,              "ID пользователя:", str(user_id)],
            ["Возраст:",      f"{age} лет",     "Этно-группа:",     ethno_group],
            ["Триаж горло:",  "Да" if sore else "Нет",
             "Курение:",      "Да" if smoking else "Нет"],
        ]
        meta_t = Table(meta, colWidths=[32*mm, 50*mm, 38*mm, 55*mm])
        meta_t.setStyle(TableStyle([
            ("FONTNAME",     (0, 0), (-1, -1), _REG),
            ("FONTNAME",     (0, 0), (0, -1),  _BOLD),
            ("FONTNAME",     (2, 0), (2, -1),  _BOLD),
            ("FONTSIZE",     (0, 0), (-1, -1), 8),
            ("TEXTCOLOR",    (0, 0), (0, -1),  NAVY),
            ("TEXTCOLOR",    (2, 0), (2, -1),  NAVY),
            ("TOPPADDING",   (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 2),
        ]))
        story.append(meta_t)
        story.append(Spacer(1, 4*mm))

        # ════════════════════════════════════════════════════════════════════
        # DISCLAIMER
        # ════════════════════════════════════════════════════════════════════
        disc_text = (
            "<b>ВНИМАНИЕ: Документ сформирован автоматизированной системой акустического "
            "скрининга. Не является клиническим диагнозом и не служит основанием для "
            "самолечения. Требует верификации специалистом (ЛОР, невролог, терапевт). "
            "Система оценивает относительные акустические отклонения от индивидуального "
            "baseline, а не абсолютную патологию.</b>"
        )
        disc_para = Paragraph(disc_text, _p("DP", _REG, 7.5, 11,
                                             colors.HexColor("#7B0000"), backColor=LIGHT_RED))
        disc_t = Table([[disc_para]], colWidths=[175*mm])
        disc_t.setStyle(TableStyle([
            ("BOX",           (0, 0), (-1, -1), 1.5, RED),
            ("BACKGROUND",    (0, 0), (-1, -1), LIGHT_RED),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ]))
        story.append(disc_t)
        story.append(Spacer(1, 4*mm))

        # ════════════════════════════════════════════════════════════════════
        # SECTION 1 — БАЗОВЫЕ АКУСТИЧЕСКИЕ МЕТРИКИ
        # ════════════════════════════════════════════════════════════════════
        story.append(Paragraph("1. БАЗОВЫЕ АКУСТИЧЕСКИЕ МЕТРИКИ", sec_s))
        story.append(Spacer(1, 1*mm))

        hnr_note  = "Субклинический шум гортани" if hnr < 15 else "Норма"
        snr_ok    = isinstance(snr, (int, float)) and snr >= 10
        j_txt, j_risk   = _flag(jitter_n,  jitter_b)
        sh_txt, sh_risk = _flag(shimmer_n, shimmer_b)

        def _sc(text, risk): return Paragraph(text, rcell_s if risk else gcell_s)

        rows1 = [
            [Paragraph("Параметр",       hcell_s),
             Paragraph("Текущее",        hcell_s),
             Paragraph("Baseline",       hcell_s),
             Paragraph("Референс",       hcell_s),
             Paragraph("Статус",         hcell_s)],

            [Paragraph("Jitter — частотное дрожание, %", cell_s),
             Paragraph(str(jitter_n),   cell_s),
             Paragraph(str(jitter_b),   cell_s),
             Paragraph("< ±30% от base", cell_s),
             _sc(j_txt, j_risk)],

            [Paragraph("Shimmer — амплитудное мерцание, %", cell_s),
             Paragraph(str(shimmer_n),  cell_s),
             Paragraph(str(shimmer_b),  cell_s),
             Paragraph("< ±30% от base", cell_s),
             _sc(sh_txt, sh_risk)],

            [Paragraph("HNR — гармоничность тракта, дБ", cell_s),
             Paragraph(f"{hnr:.1f}",    cell_s),
             Paragraph("—",             cell_s),
             Paragraph("≥ 15.0 дБ",    cell_s),
             _sc(hnr_note, hnr < 15)],

            [Paragraph("SNR — сигнал/шум, дБ", cell_s),
             Paragraph(str(snr),        cell_s),
             Paragraph("—",             cell_s),
             Paragraph("≥ 10 дБ",      cell_s),
             _sc("Норма" if snr_ok else "Шум в записи", not snr_ok)],

            [Paragraph("Индекс акустического стресса (0–10)", cell_s),
             Paragraph(str(stress),     cell_s),
             Paragraph("—",             cell_s),
             Paragraph("< 7",           cell_s),
             _sc("Повышен" if stress >= 7 else "Норма", stress >= 7)],
        ]

        row_bg = [colors.white, LIGHT_BLUE] * 10
        st1 = [
            ("BACKGROUND",     (0, 0), (-1,  0), NAVY),
            ("ROWBACKGROUNDS",  (0, 1), (-1, -1), row_bg),
            ("BOX",            (0, 0), (-1, -1), 0.8, NAVY),
            ("INNERGRID",      (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E0")),
            ("TOPPADDING",     (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING",  (0, 0), (-1, -1), 3),
            ("LEFTPADDING",    (0, 0), (-1, -1), 4),
            ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
            ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ]
        if hnr < 15:
            st1.append(("BACKGROUND", (0, 3), (-1, 3), LIGHT_RED))
        if stress >= 7:
            st1.append(("BACKGROUND", (0, 5), (-1, 5), LIGHT_ORG))

        t1 = Table(rows1, colWidths=[58*mm, 20*mm, 22*mm, 28*mm, 47*mm])
        t1.setStyle(TableStyle(st1))
        story.append(t1)
        story.append(Spacer(1, 4*mm))

        # ════════════════════════════════════════════════════════════════════
        # SECTION 2 — НЕВРОЛОГИЧЕСКИЙ МНОГОСИГНАЛЬНЫЙ СКРИНИНГ ПАРКИНСОНА
        # ════════════════════════════════════════════════════════════════════
        story.append(Paragraph("2. НЕВРОЛОГИЧЕСКИЙ СКРИНИНГ (ПАРКИНСОН / ДИЗАРТРИЯ)", sec_s))
        story.append(Spacer(1, 1*mm))

        # Итоговая строка сигналов
        if park_status in {"indeterminate", "not_assessed"}:
            sig_color = ORANGE
            sig_label = (
                f"{park_signals}/3 — оценка неопределённая"
                if park_status == "indeterminate"
                else f"{park_signals}/3 — оценка не проводилась"
            )
        else:
            sig_color = (
                RED if park_signals >= 2
                else (ORANGE if park_signals == 1 else GREEN)
            )
            sig_label = (
                f"{park_signals}/3 сигналов сработало"
                if park_signals > 0 else "0/3 — сигналы отсутствуют"
            )
        sig_style = _p("SIG", _BOLD, 9, 13, sig_color)

        story.append(Paragraph(sig_label, sig_style))
        story.append(Spacer(1, 1.5*mm))

        def _yn(val: bool) -> str:
            return "ДА — риск" if val else "нет"

        def _ync(val: bool):
            return Paragraph(_yn(val), rcell_s if val else gcell_s)

        # Tremor type label
        tremor_labels = {
            "rhythmic_4_8hz":  "Ритмический тремор 4–8 Гц",
            "mild_rhythmic":   "Слабый ритмический компонент",
            "chaotic_fatigue": "Хаотичный джиттер (утомляемость)",
            "no_tremor":       "Тремор не выявлен",
            "insufficient_data": "Недостаточно данных",
        }
        tremor_label = tremor_labels.get(tremor_type, tremor_type)

        pitch_std_txt = f"{pitch_std:.1f} Гц" if pitch_std is not None else "н/д"
        pitch_ref_txt = "≥ 15 Гц (живые интонации)"
        amp_ratio_txt = f"{amp_ratio:.2f}" if amp_ratio is not None else "н/д"
        park_prob_text = (
            "Не определена"
            if park_status == "indeterminate"
            else "Не оценивалась"
            if park_status == "not_assessed"
            else _pct(park_prob)
        )
        park_result_text = (
            "Требуется консультация"
            if park_status == "indeterminate"
            else "Не оценивалось"
            if park_status == "not_assessed"
            else "<b>ПОДТВЕРЖДЕНО</b>"
            if park_confirmed
            else ("Требует наблюдения" if park_risk else "Нет сигналов")
        )
        park_result_style = (
            rcell_s
            if park_confirmed
            else wcell_s
            if park_risk or park_status in {"indeterminate", "not_assessed"}
            else gcell_s
        )

        rows2 = [
            [Paragraph("Маркер",           hcell_s),
             Paragraph("Значение",         hcell_s),
             Paragraph("Референс",         hcell_s),
             Paragraph("Риск",             hcell_s)],

            # Signal A — tremor
            [Paragraph("Сигнал A: Тремор гортани 4–8 Гц (FFT)", cell_s),
             Paragraph(f"{tremor_label}\nBand ratio: {park_band:.3f}", cell_s),
             Paragraph("Band ratio < 0.35\nIron Lock: возраст ≥ 46", cell_s),
             _ync(pr.get("parkinson_risk", False) and park_signals >= 1 and
                  any([pr.get("tremor_type") == "rhythmic_4_8hz"]))],

            # Signal B — amplitude decay
            [Paragraph("Сигнал B: Амплитудный спад (RMS-энергия)", cell_s),
             Paragraph(
                 f"Спад громкости: {amp_ratio_txt}\n"
                 f"Наклон тренда: {amp_slope:.2e}",
                 cell_s),
             Paragraph("Конец/начало > 65%\nНаклон > -1e-5", cell_s),
             _ync(amp_risk)],

            # Signal C — pitch monotonicity
            [Paragraph("Сигнал C: Монотонность речи (SD F0)", cell_s),
             Paragraph(
                 f"SD основного тона: {pitch_std_txt}\n"
                 f"Доля voiced-кадров: {voiced_fr:.0%}",
                 cell_s),
             Paragraph(pitch_ref_txt, cell_s),
             _ync(mono_risk)],

            # Итог
            [Paragraph("<b>Вероятность патологии (акустическая)</b>", cell_s),
             Paragraph(
                 f"<b>{park_prob_text}</b>",
                 _p(
                     "PP",
                     _BOLD,
                     8,
                     11,
                     RED if park_confirmed else ORANGE
                     if park_status in {"indeterminate", "not_assessed"} or park_risk
                     else GREEN,
                 ),
             ),
             Paragraph("Подтверждено при ≥ 85%\n(3+ сессии за 7 дней)", cell_s),
             Paragraph(park_result_text, park_result_style)],
        ]

        st2 = [
            ("BACKGROUND",     (0, 0), (-1,  0), NAVY),
            ("ROWBACKGROUNDS",  (0, 1), (-1, -1), [colors.white, LIGHT_BLUE] * 10),
            ("BOX",            (0, 0), (-1, -1), 0.8, NAVY),
            ("INNERGRID",      (0, 0), (-1, -1), 0.3, colors.HexColor("#CBD5E0")),
            ("TOPPADDING",     (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",  (0, 0), (-1, -1), 4),
            ("LEFTPADDING",    (0, 0), (-1, -1), 4),
            ("RIGHTPADDING",   (0, 0), (-1, -1), 4),
            ("VALIGN",         (0, 0), (-1, -1), "MIDDLE"),
        ]
        if amp_risk:
            st2.append(("BACKGROUND", (0, 2), (-1, 2), LIGHT_RED))
        if mono_risk:
            st2.append(("BACKGROUND", (0, 3), (-1, 3), LIGHT_RED))
        if park_confirmed:
            st2.append(("BACKGROUND", (0, 4), (-1, 4), LIGHT_RED))
        elif park_risk:
            st2.append(("BACKGROUND", (0, 4), (-1, 4), LIGHT_ORG))

        t2 = Table(rows2, colWidths=[58*mm, 45*mm, 38*mm, 34*mm])
        t2.setStyle(TableStyle(st2))
        story.append(t2)
        story.append(Spacer(1, 4*mm))

        # ════════════════════════════════════════════════════════════════════
        # SECTION 3 — ИНТЕРПРЕТАЦИЯ ДЛЯ ВРАЧА
        # ════════════════════════════════════════════════════════════════════
        story.append(Paragraph("3. ИНТЕРПРЕТАЦИЯ ДЛЯ ВРАЧА", sec_s))
        story.append(Spacer(1, 1.5*mm))

        interp: list[str] = []

        if hnr < 15 and park_signals >= 1:
            interp.append(
                f"• Выявлена акустическая асимметрия спектра (HNR = {hnr:.1f} дБ, "
                "референс ≥ 15 дБ). Рекомендуется ларингоскопия или плановое УЗИ "
                "щитовидной железы для исключения органической нагрузки на возвратный нерв."
            )
        if pr.get("inflammation_confirmed"):
            interp.append(
                "• Акустические признаки нагрузки на гортань подтверждены в трёх "
                "независимых сессиях за 7 дней. Возможна хроническая воспалительная "
                "реакция слизистой — рекомендуется осмотр ЛОР."
            )

        if park_status == "indeterminate":
            interp.append(f"• {cns_diag}")
        elif park_status == "not_assessed":
            interp.append(f"• {cns_diag}")
        elif park_signals >= 2 or park_confirmed:
            prob_pct = int(park_prob * 100)
            signals_desc = []
            if pr.get("tremor_type") == "rhythmic_4_8hz":
                signals_desc.append("ритмический ларингеальный тремор 4–8 Гц")
            if amp_risk:
                signals_desc.append("прогрессирующее угасание RMS-амплитуды к концу записи")
            if mono_risk:
                pitch_v = f"{pitch_std:.1f}" if pitch_std is not None else "н/д"
                signals_desc.append(
                    f"монотонность речи (SD F0 = {pitch_v} Гц < 15 Гц"
                    " — гипокинетическая дизартрия)"
                )
            interp.append(
                f"• Зафиксировано {park_signals} из 3 независимых акустических маркеров "
                f"гипокинетической дизартрии (акустическая вероятность {prob_pct}%). "
                + (f"Активные сигналы: {', '.join(signals_desc)}. " if signals_desc else "")
                + "Рекомендуется консультация невролога с нейрофизиологической проверкой "
                "(ЭМГ, УЗДС экстракраниальных артерий)."
            )
            if cns_diag:
                story.append(Paragraph(cns_diag, disc_s))
                story.append(Spacer(1, 1*mm))
        elif park_risk and park_signals == 1:
            interp.append(
                "• Зафиксирован 1 из 3 акустических маркеров — одиночное наблюдение, "
                "не подтверждено. Рекомендуется повторный скрининг через 24–48 часов."
            )

        if not interp:
            if park_status == "assessed" and park_signals == 0 and hnr >= 15:
                interp.append("• Существенных отклонений не выявлено.")
            elif park_status == "assessed" and park_signals == 0:
                interp.append(
                    "• Существенных отклонений по маркерам Паркинсона не выявлено."
                )
                interp.append(
                    "• HNR ниже референса; это отдельный голосовой показатель, "
                    "не входящий в оценку трёх маркеров Паркинсона."
                )
            else:
                interp.append(
                    "• Акустические параметры голосового тракта в пределах допустимых "
                    "отклонений от индивидуального baseline. "
                    "Клинически значимых маркеров не обнаружено."
                )
        if stress >= 7 and not pr.get("stress_analysis_blocked"):
            interp.append(
                f"• Индекс акустического стресса {stress}/10. "
                "Рекомендуется снижение психоэмоциональной нагрузки и динамическое наблюдение."
            )

        for line in interp:
            story.append(Paragraph(line, body_s))
            story.append(Spacer(1, 1.5*mm))

        story.append(Spacer(1, 3*mm))
        story.append(HRFlowable(width="100%", thickness=0.6, color=NAVY))
        story.append(Spacer(1, 2*mm))

        # ════════════════════════════════════════════════════════════════════
        # SECTION 4 — ИНСТРУКЦИЯ ДЛЯ ПАЦИЕНТА
        # ════════════════════════════════════════════════════════════════════
        story.append(Paragraph("4. ИНСТРУКЦИЯ ДЛЯ ПАЦИЕНТА", _p("IH", _BOLD, 8.5, 12, NAVY)))
        story.append(Spacer(1, 1*mm))
        for inst in [
            "1. Передайте этот документ врачу (ЛОР, невролог, терапевт) — "
            "он содержит акустические данные, а не диагноз.",
            "2. Не прекращайте и не начинайте лечение на основании этого отчёта.",
            "3. Для повторного скрининга запишите голосовое ≥ 40 секунд в тихом помещении.",
            "4. Дополнительно доступен тест диадохокинеза (/ddk) — 10 сек «па-па-па» — "
            "для оценки скорости артикуляции.",
            "5. Метрики рассчитаны относительно личного baseline — "
            "индивидуальная норма у каждого своя.",
        ]:
            story.append(Paragraph(inst, foot_s))
            story.append(Spacer(1, 1*mm))

        story.append(Spacer(1, 2*mm))
        story.append(Paragraph(
            f"Сгенерировано: {now}  |  Vocal Health AI — скрининг с учётом этно-группы  |  "
            f"User ID: {user_id}",
            tiny_s,
        ))

        doc.build(story)
