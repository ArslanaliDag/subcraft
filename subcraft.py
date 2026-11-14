#!/usr/bin/env python3
"""
subcraft — создание русских субтитров для видео на лакском (или любом другом языке).

Как это работает:
1. Извлекает аудио из видео (ffmpeg).
2. Определяет границы речевых фраз с помощью Silero VAD — детектора голоса/пауз,
   который работает для ЛЮБОГО языка (в отличие от Whisper, который не знает
   лакский и не может нарезать его на фразы).
3. Сшивает таймкоды с твоим переводом в файл субтитров (.srt).
4. Вшивает субтитры в видео (ffmpeg, фильтр subtitles) или просто сохраняет .srt.

Два режима работы с переводом:
- Если в файле перевода есть строки с таймкодами вида
      # 1  [00:00:00,376 -> 00:00:02,920]  (...)
  скрипт использует ИХ как есть. Это позволяет вручную править тайминги под
  смысловой перевод: склеивать фразы, разбивать, двигать время.
- Если таймкодов нет (просто список строк перевода) — скрипт сам нарезает
  фразы через VAD и сопоставляет построчно.

Примеры:
    # 1) Получить шаблон (список фраз с таймкодами):
    python subcraft.py video.mp4 --make-template perevod.txt

    # Для русского (или другого языка, который Whisper знает) можно
    # распознать речь автоматически и вписать текст сразу в шаблон:
    python subcraft.py video.mp4 --make-template perevod.txt --transcribe

    # 2) Заполнить перевод (или проверить распознанный) и поправить таймкоды.

    # 3) Сгенерировать субтитры и вшить их в видео:
    python subcraft.py video.mp4 perevod.txt --out result.mp4

    # Только сгенерировать .srt (без вшивки):
    python subcraft.py video.mp4 perevod.txt --no-burn --srt subtitles.srt
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# ffmpeg
# ---------------------------------------------------------------------------

def find_ffmpeg() -> str:
    """Ищем ffmpeg: сначала в PATH, потом в пакете imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return ""


def require_ffmpeg() -> str:
    exe = find_ffmpeg()
    if not exe:
        sys.exit(
            "ОШИБКА: ffmpeg не найден.\n"
            "Установите его одним из способов:\n"
            "  1) winget install Gyan.FFmpeg  (полная сборка с libass, рекомендую)\n"
            "  2) pip install imageio-ffmpeg  (запасной вариант)\n"
        )
    return exe


def run(cmd: list, description: str) -> None:
    print(f"[ffmpeg] {description}...")
    print("  $", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ОШИБКА при выполнении: {description}\n{result.stderr[-2000:]}")
    print("  Готово.")


def extract_audio(ffmpeg: str, video: Path, out_wav: Path) -> Path:
    """Извлекаем моно-аудио 16 кГц (это нужно Whisper)."""
    run(
        [ffmpeg, "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
         "-acodec", "pcm_s16le", str(out_wav)],
        "извлечение аудио",
    )
    return out_wav


def escape_subtitles_path(path: Path) -> str:
    """Экранируем путь для фильтра ffmpeg 'subtitles' (Windows)."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    return s


def burn_subtitles(ffmpeg: str, video: Path, srt: Path, out: Path,
                   font_size: int = 14, margin_v: int = 25) -> None:
    """Вшиваем субтитры в видео (фильтр subtitles требует сборку ffmpeg с libass).

    font_size — размер текста (меньше = мельче).
    margin_v  — отступ от нижнего края (больше = выше).
    """
    style = f"FontSize={font_size},MarginV={margin_v}"
    vf = f"subtitles='{escape_subtitles_path(srt)}':force_style='{style}'"
    run(
        [ffmpeg, "-y", "-i", str(video), "-vf", vf, "-c:a", "copy", str(out)],
        "вшивка субтитров в видео",
    )


# ---------------------------------------------------------------------------
# Silero VAD (границы речевых фраз)
# ---------------------------------------------------------------------------

def get_segments(audio_path: Path, min_silence_ms: int, max_speech_s: float) -> list:
    """Возвращает список (start, end, text) речевых фраз через Silero VAD.

    Silero VAD — детектор речи/пауз, который работает для ЛЮБОГО языка,
    потому что ищет не слова, а наличие голоса и тишины. Для языков, которые
    Whisper не знает (лакский), это надёжный способ получить границы фраз.
    """
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    print("[vad] определение границ речевых фраз (Silero VAD)...")
    audio = decode_audio(str(audio_path))

    options = VadOptions(
        threshold=0.5,
        min_speech_duration_ms=250,            # отбрасываем звуки короче 250 мс
        max_speech_duration_s=max_speech_s,    # принудительно режем длинную речь
        min_silence_duration_ms=min_silence_ms,  # пауза, разделяющая фразы
        speech_pad_ms=200,                     # небольшой запас по краям
    )
    chunks = get_speech_timestamps(audio, options, sampling_rate=16000)

    result = []
    for c in chunks:
        result.append((c["start"] / 16000.0, c["end"] / 16000.0, ""))
    return result


def transcribe_segments(audio_path: Path, model_size: str, language: str) -> list:
    """Распознаёт речь через Whisper и возвращает (start, end, text).

    В отличие от VAD (который даёт только границы фраз), Whisper понимает
    ~100 языков (русский, английский и т.д.) и сам пишет текст. Для языков,
    которых Whisper НЕ знает (лакский), этот способ не работает — там нужен VAD
    и ручной перевод.
    """
    from faster_whisper import WhisperModel

    print(f"[asr] загрузка модели Whisper '{model_size}' (первый запуск скачает её)...")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    print(f"[asr] распознавание речи (язык: {language})...")

    lang = None if language == "auto" else language
    segments, info = model.transcribe(
        str(audio_path),
        language=lang,
        vad_filter=True,
        beam_size=5,
    )

    result = []
    for seg in segments:
        result.append((seg.start, seg.end, seg.text.strip()))
    return result


# ---------------------------------------------------------------------------
# SRT
# ---------------------------------------------------------------------------

def fmt_ts(seconds: float) -> str:
    """Формат таймкода SRT: HH:MM:SS,mmm."""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def read_translation(txt_path: Path) -> list:
    """Читаем перевод: одна непустая строка = одна фраза.

    Игнорируем пустые строки и комментарии (строки, начинающиеся с '#'),
    поэтому можно заполнять перевод прямо в файле-шаблоне, оставляя
    строки-подсказки с таймкодами. utf-8-sig корректно обрабатывает BOM.
    """
    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8-sig").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def build_srt(segments, translation: list, out_srt: Path) -> None:
    """Сшиваем таймкоды VAD с построчным переводом в .srt."""
    entries = []
    for i, (start, end, _original) in enumerate(segments):
        text = translation[i] if i < len(translation) else ""
        entries.append((start, end, text))
    write_srt(entries, out_srt)


def write_srt(entries: list, out_srt: Path) -> None:
    """Записываем .srt из списка (start, end, text)."""
    blocks = []
    for i, (start, end, text) in enumerate(entries, 1):
        blocks.append(f"{i}\n{fmt_ts(start)} --> {fmt_ts(end)}\n{text}\n")
    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    print(f"[srt] сохранено: {out_srt} ({len(blocks)} субтитров)")


# ---------------------------------------------------------------------------
# Чтение шаблона с явными таймкодами
# ---------------------------------------------------------------------------

# Таймкод вида [HH:MM:SS,mmm -> HH:MM:SS,mmm]
_TS_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*->\s*(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


def _parse_ts(h, m, s, ms) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_template(txt_path: Path):
    """Читаем файл-шаблон, извлекая ЯВНЫЕ таймкоды и текст перевода.

    Формат блока:
        # N  [start -> end]  (любой комментарий)
        текст перевода (одна или несколько строк)

    Возвращает список (start, end, text). Если в файле нет ни одного таймкода
    (т.е. это просто список перевода без разметки) — возвращает None, и тогда
    используется нарезка через VAD.
    """
    lines = txt_path.read_text(encoding="utf-8-sig").splitlines()
    entries = []
    cur_start = cur_end = None
    cur_text = []
    found_ts = False

    for ln in lines:
        m = _TS_RE.search(ln)
        if m:
            found_ts = True
            if cur_start is not None:
                entries.append((cur_start, cur_end, "\n".join(cur_text)))
            h1, m1, s1, ms1, h2, m2, s2, ms2 = m.groups()
            cur_start = _parse_ts(h1, m1, s1, ms1)
            cur_end = _parse_ts(h2, m2, s2, ms2)
            cur_text = []
        elif ln.strip() and not ln.strip().startswith("#"):
            cur_text.append(ln.strip())

    if cur_start is not None:
        entries.append((cur_start, cur_end, "\n".join(cur_text)))

    return entries if found_ts else None


# ---------------------------------------------------------------------------
# Шаблон перевода
# ---------------------------------------------------------------------------

def write_template(segments, out_txt: Path) -> None:
    """Создаём txt-шаблон: фраза с таймкодом и текстом (если он есть).

    Для VAD текст пустой — ты впишешь перевод сам. Для Whisper (--transcribe)
    текст уже распознан и вписан автоматически.
    """
    lines = []
    for i, (start, end, text) in enumerate(segments, 1):
        lines.append(f"# {i}  [{fmt_ts(start)} -> {fmt_ts(end)}]  (длительность {end - start:.1f} с)")
        lines.append(text)
    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"[template] шаблон: {out_txt} ({len(segments)} фраз)")
    if any(text for _, _, text in segments):
        print("  Текст распознан автоматически — проверьте и поправьте при необходимости.")
    else:
        print("  Заполните перевод в строках между комментариями '# ...'.")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="subcraft — русские субтитры для видео на любом языке.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("video", help="путь к видеофайлу")
    p.add_argument("translation", nargs="?", help="txt-файл с построчным переводом")
    p.add_argument("--out", default="result.mp4", help="выходное видео (по умолчанию result.mp4)")
    p.add_argument("--srt", default="subtitles.srt", help="путь к .srt (по умолчанию subtitles.srt)")
    p.add_argument("--min-silence", type=int, default=400, metavar="MS",
                   help="минимальная пауза между фразами в мс (по умолчанию 400). Меньше = больше фраз")
    p.add_argument("--max-speech", type=float, default=7.0, metavar="SEC",
                   help="максимальная длина фразы в секундах (по умолчанию 7)")
    p.add_argument("--font-size", type=int, default=14, metavar="N",
                   help="размер текста субтитров (по умолчанию 14; меньше = мельче)")
    p.add_argument("--margin-v", type=int, default=25, metavar="N",
                   help="отступ от нижнего края (по умолчанию 25; больше = выше)")
    p.add_argument("--no-burn", action="store_true", help="не вшивать субтитры, только создать .srt")
    p.add_argument("--force", action="store_true", help="продолжать, даже если число строк перевода != числу фраз")
    p.add_argument("--make-template", metavar="FILE", help="создать txt-шаблон перевода и выйти")
    p.add_argument("--transcribe", action="store_true",
                   help="распознать речь автоматически через Whisper (для русского и др. языков, которые Whisper знает)")
    p.add_argument("--language", default="ru", metavar="LANG",
                   help="код языка для распознавания: ru, en, auto и т.д. (по умолчанию ru)")
    p.add_argument("--model", default="small", metavar="NAME",
                   help="модель Whisper: tiny/base/small/medium/large (по умолчанию small)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    video = Path(args.video)
    if not video.exists():
        sys.exit(f"ОШИБКА: видео не найдено: {video}")

    # --- Режим --make-template: нарезаем фразы (VAD или Whisper) ---
    if args.make_template:
        ffmpeg = require_ffmpeg()
        wav = video.with_suffix(".wav")
        extract_audio(ffmpeg, video, wav)
        if args.transcribe:
            segments = transcribe_segments(wav, args.model, args.language)
            print(f"[asr] распознано фраз: {len(segments)}")
        else:
            segments = get_segments(wav, args.min_silence, args.max_speech)
            print(f"[vad] найдено фраз: {len(segments)}")
        write_template(segments, Path(args.make_template))
        if wav.exists():
            wav.unlink()
        return

    # --- Обычный режим: читаем перевод ---
    if not args.translation:
        sys.exit("ОШИБКА: укажите txt-файл с переводом (или используйте --make-template).")

    srt = Path(args.srt)
    entries = parse_template(Path(args.translation))

    if entries is not None:
        # В файле есть явные таймкоды — используем их как есть (VAD не нужен)
        print(f"[template] найдено блоков с таймкодами: {len(entries)}")
        write_srt(entries, srt)
    else:
        # Таймкодов нет — нарезаем через VAD и сопоставляем со строками перевода
        ffmpeg = require_ffmpeg()
        wav = video.with_suffix(".wav")
        extract_audio(ffmpeg, video, wav)
        segments = get_segments(wav, args.min_silence, args.max_speech)
        print(f"[vad] найдено фраз: {len(segments)}")
        translation = read_translation(Path(args.translation))
        print(f"[translate] строк перевода: {len(translation)}")

        if len(translation) != len(segments):
            msg = (
                f"ВНИМАНИЕ: число строк перевода ({len(translation)}) "
                f"не совпадает с числом фраз ({len(segments)})."
            )
            if args.force:
                print(msg + " Продолжаю (недостающие строки будут пустыми).")
            else:
                sys.exit(
                    msg + "\n"
                    "Исправьте перевод или запустите с --force.\n"
                    "Подсказка: используйте --make-template, чтобы увидеть точное число фраз."
                )

        build_srt(segments, translation, srt)
        if wav.exists():
            wav.unlink()

    # --- Вшивка ---
    if args.no_burn:
        print("Пропускаю вшивку (--no-burn). Субтитры сохранены в .srt.")
    else:
        ffmpeg = require_ffmpeg()
        burn_subtitles(ffmpeg, video, srt, Path(args.out), args.font_size, args.margin_v)
        print(f"Готово! Видео с субтитрами: {args.out}")


if __name__ == "__main__":
    main()
