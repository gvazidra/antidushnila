"""Веб-интерфейс «Антидушнилы» на Gradio.

Запуск:
    python app.py
    python app.py --host 0.0.0.0 --port 7860 --share

Если Gradio не установлен, установите зависимости: pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila.analyzer import get_default_analyzer  # noqa: E402
from antidushnila.files import FileLoadError, load_uploaded_file  # noqa: E402
from antidushnila.ui_logic import (  # noqa: E402
    UI_EXAMPLES,
    analyze_for_ui,
    comparison_html,
    highlight_sentences_html,
    methodology_html,
    recommendations_html,
    sentences_dataframe,
    simplified_markdown,
    summary_html,
)

MODE_CHOICES = [
    ("Авто: rubert-tiny2 → TF-IDF → правила", "auto"),
    ("Только правила (индекс по словарю)", "rules"),
    ("TF-IDF + логистическая регрессия", "sklearn"),
    ("rubert-tiny2 (дообученная модель)", "transformer"),
]
MODE_LABELS = [label for label, _ in MODE_CHOICES]
MODE_MAP = {label: mode for label, mode in MODE_CHOICES}
DEFAULT_MODE_LABEL = MODE_LABELS[0]

INTRO_MARKDOWN = """
# 🧐 Антидушнила

Сервис анализирует русскоязычные сообщения и оценивает **речевую перегруженность**
(канцеляризмы, плеоназмы, вводные слова, повторы, пассивные и слишком сложные конструкции).

* **Индекс «душности»** — от 0 до 100, чем выше, тем тяжелее текст.
* **Три уровня:** 🟢 низкая (0–17), 🟠 средняя (18–54), 🔴 высокая (55–100).
* **Подсветка формулировок**: цвет предложения показывает его уровень, а цветные слова
  с волнистым подчёркиванием — конкретные перегруженные обороты (с пояснением в подсказке).
* **Загрузка файлов**: можно вставить текст или загрузить файл `.txt` / `.docx`.
* **Рекомендации** подсказывают, что именно заменить или убрать.
* **Упрощение** переписывает текст проще и сравнивает версии «до / после».
* Вкладка **«Как считается»** объясняет правила, веса и пороги индекса.

> Локальный прототип: данные никуда не отправляются, регистрация не нужна.
"""


def _warning_html(message: str) -> str:
    return (
        '<div style="background:#fff3e0;border:1px solid #ffb74d;border-radius:8px;'
        f'padding:8px 12px;margin-bottom:8px;color:#7a4f01;">⚠️ {html.escape(message)}</div>'
    )


def _info_html(message: str) -> str:
    return (
        '<div style="background:#e8f5e9;border:1px solid #81c784;border-radius:8px;'
        f'padding:8px 12px;margin-bottom:8px;color:#1b5e20;">📄 {html.escape(message)}</div>'
    )


def _file_name(file_value) -> str:
    if isinstance(file_value, (list, tuple)):
        file_value = file_value[0] if file_value else None
    if isinstance(file_value, dict):
        file_value = file_value.get("path") or file_value.get("name")
    elif not isinstance(file_value, (str, Path)) and hasattr(file_value, "name"):
        file_value = getattr(file_value, "name")
    if not file_value:
        return ""
    return Path(str(file_value)).name


def run_analysis_ui(text: str, mode_label: str = DEFAULT_MODE_LABEL, use_paraphraser: bool = False):
    """Обработчик кнопки «Проанализировать»: возвращает кортеж для компонентов Gradio."""
    mode = MODE_MAP.get(mode_label, "auto")
    warning = ""
    try:
        analyzer = get_default_analyzer(mode)
    except Exception as exc:  # выбранный движок недоступен — честно сообщаем и берём правила
        analyzer = get_default_analyzer("rules")
        warning = (
            f"Режим «{mode_label}» недоступен: {exc}. "
            "Используется анализ по правилам."
        )
    payload = analyze_for_ui(
        text,
        analyzer=analyzer,
        use_paraphraser=bool(use_paraphraser),
    )
    summary = str(payload["summary_html"])
    if warning:
        summary = f"{_warning_html(warning)}{summary}"
    return (
        payload["highlight_html"],
        summary,
        payload["recommendations_html"],
        payload["sentences_df"],
        payload["simplified_markdown"],
        payload["comparison_html"],
    )


def load_file_ui(file_value, mode_label: str = DEFAULT_MODE_LABEL, use_paraphraser: bool = False):
    """Обработчик загрузки файла .txt/.docx: извлекает текст и сразу запускает разбор.

    Возвращает 7 значений: текст в поле ввода и шесть блоков результата
    (как ``run_analysis_ui``). При ошибке показывает предупреждение в сводке.
    """
    if file_value is None or file_value == "" or file_value == []:
        return clear_ui()  # файл убрали из поля загрузки — очищаем и результат
    file_name = _file_name(file_value)
    try:
        text = load_uploaded_file(file_value)
    except FileLoadError as exc:
        outputs = list(clear_ui())
        outputs[2] = f"{_warning_html(f'Не удалось загрузить файл «{file_name}»: {exc}')}{outputs[2]}"
        return tuple(outputs)
    except Exception as exc:  # неожиданная ошибка чтения — не роняем интерфейс
        outputs = list(clear_ui())
        outputs[2] = (
            f"{_warning_html(f'Не удалось загрузить файл «{file_name}»: {exc}')}{outputs[2]}"
        )
        return tuple(outputs)
    if not str(text).strip():
        outputs = list(clear_ui())
        outputs[2] = (
            f"{_warning_html(f'В файле «{file_name}» не найден текст для анализа.')}{outputs[2]}"
        )
        return tuple(outputs)

    outputs = list(run_analysis_ui(text, mode_label, use_paraphraser))
    outputs[1] = (
        f"{_info_html(f'Загружен файл «{file_name}»: извлечено слов — ' + str(len(text.split())))}"
        f"{outputs[1]}"
    )
    return (text, *outputs)


def clear_ui():
    """Обработчик кнопки «Очистить»: возвращает пустое состояние интерфейса."""
    return (
        "",
        highlight_sentences_html(None),
        summary_html(None),
        recommendations_html(None),
        sentences_dataframe(None),
        simplified_markdown(None),
        comparison_html(None),
    )


def build_demo():
    """Собрать Gradio-приложение (используется в main и в тестах)."""
    import gradio as gr

    with gr.Blocks(title="Антидушнила — анализ перегруженности речи") as demo:
        gr.Markdown(INTRO_MARKDOWN)
        with gr.Row():
            with gr.Column(scale=3, min_width=320):
                textbox = gr.Textbox(
                    label="Сообщение для анализа",
                    placeholder="Вставьте или напишите сообщение на русском языке…",
                    lines=5,
                    max_lines=14,
                )
                file_input = gr.File(
                    label="Или загрузите файл .txt / .docx",
                    file_types=[".txt", ".docx", ".doc"],
                    type="filepath",
                    file_count="single",
                    elem_id="ad-file-upload",
                )
                gr.Markdown(
                    "*После загрузки `.txt` или `.docx` текст автоматически извлекается в поле выше "
                    "и сразу анализируется. Старый формат `.doc` нужно пересохранить как `.docx`.*"
                )
                with gr.Row():
                    analyze_btn = gr.Button("Проанализировать", variant="primary")
                    clear_btn = gr.Button("Очистить")
                mode_radio = gr.Radio(
                    choices=MODE_LABELS,
                    value=DEFAULT_MODE_LABEL,
                    label="Движок анализа",
                    info=(
                        "«Авто» выбирает лучший доступный: дообученная rubert-tiny2 → "
                        "TF-IDF + LogReg → правила. Без torch/transformers работает TF-IDF и правила."
                    ),
                )
                use_paraphraser = gr.Checkbox(
                    label="Дополнительно перефразировать через rut5-base-paraphraser (экспериментально)",
                    value=False,
                    info=(
                        "Требует torch и transformers и скачивания модели; варианты принимаются "
                        "только после проверки сохранения чисел, отрицаний и имён."
                    ),
                )
                gr.Examples(
                    examples=[[example["text"]] for example in UI_EXAMPLES],
                    inputs=[textbox],
                    label="Примеры для проверки",
                )
            with gr.Column(scale=2, min_width=280):
                summary_out = gr.HTML(value=summary_html(None))

        with gr.Tabs():
            with gr.Tab("Подсветка предложений"):
                highlight_out = gr.HTML(value=highlight_sentences_html(None))
                sentences_out = gr.Dataframe(
                    value=sentences_dataframe(None),
                    headers=["№", "Предложение", "Слов", "Индекс", "Уровень", "Замечания"],
                    datatype=["number", "str", "number", "number", "str", "str"],
                    interactive=False,
                    wrap=True,
                    label="Разбор по предложениям",
                )
            with gr.Tab("Рекомендации"):
                rec_out = gr.HTML(value=recommendations_html(None))
            with gr.Tab("Упрощение и сравнение"):
                simp_out = gr.Markdown(value=simplified_markdown(None))
                compare_out = gr.HTML(value=comparison_html(None))
            with gr.Tab("Как считается"):
                gr.HTML(value=methodology_html())

        outputs = [highlight_out, summary_out, rec_out, sentences_out, simp_out, compare_out]
        analyze_btn.click(
            run_analysis_ui,
            inputs=[textbox, mode_radio, use_paraphraser],
            outputs=outputs,
        )
        textbox.submit(
            run_analysis_ui,
            inputs=[textbox, mode_radio, use_paraphraser],
            outputs=outputs,
        )
        file_input.change(
            load_file_ui,
            inputs=[file_input, mode_radio, use_paraphraser],
            outputs=[textbox, *outputs],
        )

        def _clear():
            text_value, highlight, summary, recs, table, simp, compare = clear_ui()
            return None, text_value, highlight, summary, recs, table, simp, compare

        clear_btn.click(
            _clear,
            inputs=None,
            outputs=[
                file_input,
                textbox,
                highlight_out,
                summary_out,
                rec_out,
                sentences_out,
                simp_out,
                compare_out,
            ],
        )
    return demo


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Веб-интерфейс «Антидушнила» (Gradio)")
    parser.add_argument("--host", default="127.0.0.1", help="Адрес прослушивания")
    parser.add_argument("--port", type=int, default=7860, help="Порт")
    parser.add_argument("--share", action="store_true", help="Создать публичную ссылку Gradio")
    parser.add_argument("--no-browser", action="store_true", help="Не открывать браузер автоматически")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import gradio as gr  # noqa: F401
    except Exception as exc:
        print(
            "Gradio не установлен. Установите зависимости: pip install -r requirements.txt\n"
            f"Подробность: {exc}",
            file=sys.stderr,
        )
        return 2
    demo = build_demo()
    launch_kwargs = {"server_name": args.host, "server_port": args.port, "share": args.share}
    if args.no_browser:
        launch_kwargs["inbrowser"] = False
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
