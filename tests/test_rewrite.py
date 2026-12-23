# -*- coding: utf-8 -*-
"""Тесты контекстных правок: упрощение применяет рекомендации из разбора."""

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from antidushnila import rewrite  # noqa: E402
from antidushnila.analyzer import Analyzer  # noqa: E402
from antidushnila.rewrite import morphology_available, split_long_sentence  # noqa: E402
from antidushnila.simplify import rule_based_simplify, simplify_text  # noqa: E402

LAB_TEXT = (
    "Паролем является ФАМИЛИЯ НА РУССКОМ ЯЗЫКЕ правообладателя программы. "
    "А именно: ПОПЫТКИ НЕ ОБНУЛЯЮТСЯ в случае, если «хитрик-бандит» с целью увеличения "
    "числа попыток прерывает исполнение программы с целью «обмана» программы, думая, что "
    "при следующем запуске программы у него снова будет ТРИ ПОПЫТКИ. "
    "Если пароль ХОТЯ БЫ ПРИ КАКОЙ-ЛИБО ПОПЫТКЕ набран верно, ТО НА ЭКРАН ВЫВОДИТСЯ СНАЧАЛА "
    "ПОСЕРЕДИНЕ ЧЕРНОГО-ЧЕРНОГО ЭКРАНА СООБЩЕНИЕ «GIANT!!!», а затем ЧЕРНЫЙ-ЧЕРНЫЙ ЭКРАН "
    "ЗАПОЛНЯЕТСЯ 4 000 СИМВОЛАМИ ДОЛЛАРА!"
)


def simplify(text):
    return rule_based_simplify(text)[0]


class NoMorphologyFallbackTests(unittest.TestCase):
    """Без pymorphy3 правки, требующие падежа, пропускаются, а не портят текст."""

    def test_without_morphology_case_rewrites_are_skipped(self):
        with mock.patch.object(rewrite, "get_morph", return_value=None):
            self.assertEqual(
                simplify("В рамках подготовки к семинару мы читали статьи."),
                "В рамках подготовки к семинару мы читали статьи.",
            )
            # Правки без падежа работают и без морфологии
            self.assertEqual(
                simplify("Мы собрались с целью обсуждения проекта."),
                "Мы собрались для обсуждения проекта.",
            )
            self.assertEqual(simplify("Хочу отметить, что отчёт готов."), "Отчёт готов.")


@unittest.skipUnless(morphology_available(), "нужен pymorphy3")
class ContextualRewriteTests(unittest.TestCase):
    def assertSimplified(self, text, expected):
        self.assertEqual(simplify(text), expected)

    def test_s_celyu(self):
        self.assertSimplified(
            "Мы собрались с целью обсуждения нового проекта.",
            "Мы собрались для обсуждения нового проекта.",
        )
        self.assertSimplified(
            "Я пришёл с целью узнать расписание.", "Я пришёл, чтобы узнать расписание."
        )
        self.assertSimplified(
            "Мы встретились с целью того, чтобы обсудить план.",
            "Мы встретились, чтобы обсудить план.",
        )

    def test_yavlyaetsya(self):
        self.assertSimplified("Москва является столицей России.", "Москва — столица России.")
        self.assertSimplified("Паролем является фамилия автора.", "Пароль — фамилия автора.")
        self.assertSimplified(
            "Главной задачей является подготовка отчёта.", "Главная задача — подготовка отчёта."
        )
        self.assertSimplified("Это не является ошибкой.", "Это не ошибка.")
        self.assertSimplified("Проект является важной частью курса.", "Проект — важная часть курса.")
        # Словарная замена по-прежнему работает, когда после неё нет существительного
        self.assertSimplified("Эта задача является важной для нас.", "Эта задача важна для нас.")

    def test_case_governed_phrases(self):
        self.assertSimplified(
            "В рамках проекта мы сделали сайт.", "В проекте мы сделали сайт."
        )
        self.assertSimplified(
            "В рамках конференции выступили пять докладчиков.",
            "На конференции выступили пять докладчиков.",
        )
        self.assertSimplified(
            "Оплата производится в соответствии с новым графиком.",
            "Оплата производится по новому графику.",
        )
        self.assertSimplified(
            "На основании результатов проверки было принято решение.",
            "По результатам проверки было принято решение.",
        )
        self.assertSimplified("Пишу по вопросу сдачи экзамена.", "Пишу о сдаче экзамена.")
        self.assertSimplified(
            "У нас вопросы в части оплаты обучения.", "У нас вопросы по оплате обучения."
        )
        self.assertSimplified(
            "Нужно проверить код на предмет ошибок.", "Нужно проверить код на ошибки."
        )

    def test_requests(self):
        self.assertSimplified("Не могли бы вы прислать отчёт?", "Можете прислать отчёт?")
        self.assertSimplified(
            "Не могли бы вы прислать отчёт до пятницы.", "Пришлите, пожалуйста, отчёт до пятницы."
        )

    def test_conjunction_keeps_comma(self):
        self.assertSimplified(
            "Я опоздал в связи с тем, что автобус сломался.",
            "Я опоздал, так как автобус сломался.",
        )
        self.assertSimplified(
            "В случае, если ты не придёшь, напиши мне.", "Если ты не придёшь, напиши мне."
        )

    def test_proper_nouns_are_not_inflected(self):
        self.assertSimplified(
            "В рамках Олимпиады мы решили пять задач.",
            "В рамках Олимпиады мы решили пять задач.",
        )


@unittest.skipUnless(morphology_available(), "нужен pymorphy3")
class DictionaryCaseAgreementTests(unittest.TestCase):
    """Словарные замены, которые раньше ломали падеж или пунктуацию."""

    def assertSimplified(self, text, expected):
        self.assertEqual(simplify(text), expected)

    def test_v_svyazi_s(self):
        self.assertSimplified("Я пишу в связи с отъездом.", "Я пишу из-за отъезда.")
        self.assertSimplified(
            "Извините, в связи с пробками я опоздаю.", "Извините, из-за пробок я опоздаю."
        )
        self.assertSimplified(
            "Погода отличная, в связи с чем предлагаю прогулку.",
            "Погода отличная, поэтому предлагаю прогулку.",
        )

    def test_posredstvom(self):
        self.assertSimplified(
            "Направляйте обращения посредством электронной почты.",
            "Направляйте обращения через электронную почту.",
        )

    def test_if_needed(self):
        self.assertSimplified("В случае необходимости могу помочь.", "Если нужно, могу помочь.")
        self.assertSimplified("Пишите при необходимости.", "Пишите, если нужно.")
        self.assertSimplified(
            "В случае необходимости уточнения данных прошу уведомить меня.",
            "Если нужно уточнение данных, прошу уведомить меня.",
        )
        self.assertSimplified(
            "В случае необходимости продления прошу сообщить.",
            "Если нужно продление, прошу сообщить.",
        )

    def test_verbal_noun_object_case(self):
        self.assertSimplified(
            "Нужно провести проверку документов до пятницы.",
            "Нужно проверить документы до пятницы.",
        )
        self.assertSimplified("Мы провели проверку.", "Мы проверили.")

    def test_please_with_officialese_verb(self):
        self.assertSimplified(
            "Прошу вас осуществить подготовку отчёта.", "Сделайте, пожалуйста, подготовку отчёта."
        )
        # «произвести проверку» меняет управление — глагол не подменяем
        self.assertSimplified(
            "Прошу вас произвести проверку файла.", "Произведите, пожалуйста, проверку файла."
        )

    def test_therefore_keeps_comma_before_clause(self):
        self.assertSimplified(
            "В соответствии с вышеизложенным, в связи с тем, что вы не предоставили "
            "документы, мы вынуждены отказать.",
            "Поэтому, так как вы не предоставили документы, мы вынуждены отказать.",
        )
        self.assertSimplified("Поэтому, я пришёл.", "Поэтому я пришёл.")

    def test_short_adjectives(self):
        self.assertSimplified(
            "Явка всех членов группы является обязательной.", "Явка всех членов группы обязательна."
        )
        self.assertSimplified(
            "Дальнейшее рассмотрение вопроса является нецелесообразным.",
            "Дальнейшее рассмотрение вопроса нецелесообразно.",
        )
        self.assertSimplified(
            "Сегодня наиболее актуальной является тема космоса.",
            "Сегодня наиболее актуальна тема космоса.",
        )

    def test_v_ramkah_prepositions(self):
        self.assertSimplified(
            "В рамках домашнего задания нужно решить две задачи.",
            "В домашнем задании нужно решить две задачи.",
        )
        self.assertSimplified(
            "В рамках организации встречи я написал всем.", "При организации встречи я написал всем."
        )
        self.assertSimplified(
            "В рамках нашей договорённости напоминаю о встрече.",
            "По нашей договорённости напоминаю о встрече.",
        )

    def test_s_celyu_before_number(self):
        self.assertSimplified("С целью 3 раза проверить код.", "Чтобы 3 раза проверить код.")
        self.assertSimplified("Мы ушли с целью 2024 года.", "Мы ушли с целью 2024 года.")


@unittest.skipUnless(morphology_available(), "нужен pymorphy3")
class RobustnessTests(unittest.TestCase):
    def test_caps_sentence_does_not_block_other_sentences(self):
        # Слова КАПСОМ проверка смысла считает важными — такое предложение
        # остаётся как было, но соседние всё равно упрощаются.
        self.assertEqual(
            simplify(
                "С ЦЕЛЬЮ ЭКОНОМИИ ВРЕМЕНИ ПРОШУ ВАС ПРИСЛАТЬ ОТЧЁТ. "
                "С целью экономии времени пишу кратко."
            ),
            "С ЦЕЛЬЮ ЭКОНОМИИ ВРЕМЕНИ ПРОШУ ВАС ПРИСЛАТЬ ОТЧЁТ. Для экономии времени пишу кратко.",
        )

    def test_paragraphs_and_line_breaks_are_preserved(self):
        self.assertEqual(
            simplify(
                "Первый абзац с целью проверки.\n\nВторой абзац: паролем является фамилия."
                "\nТретья строка, в общем, тут."
            ),
            "Первый абзац для проверки.\n\nВторой абзац: пароль — фамилия.\nТретья строка тут.",
        )

    def test_degenerate_inputs_do_not_crash(self):
        analyzer = Analyzer(engine="rules")
        for text in ["", "   ", "\n\n", "...", "с целью", "является", "Прошу вас",
                     "Не могли бы вы", "В рамках", "Hello, world."]:
            with self.subTest(text=text):
                simplify_text(text, analyzer=analyzer, use_paraphraser=False)


class SplitLongSentenceTests(unittest.TestCase):
    def test_splits_at_safe_boundary(self):
        text = (
            "Сначала мы подготовили данные и проверили их на ошибки, а затем обучили модель "
            "на выборке и сравнили результаты с базовым решением на тестовом наборе."
        )
        self.assertEqual(
            simplify(text),
            "Сначала мы подготовили данные и проверили их на ошибки. Затем обучили модель "
            "на выборке и сравнили результаты с базовым решением на тестовом наборе.",
        )

    def test_short_sentence_not_split(self):
        text = "Мы устали, но довольны результатом работы."
        self.assertEqual(split_long_sentence(text, 24), (text, []))

    def test_does_not_split_inside_quotes_or_brackets(self):
        text = (
            "Он сказал «мы долго готовили данные для обучения, но модель так и не сошлась на "
            "нашей выборке» и ушёл домой пораньше в тот день."
        )
        self.assertEqual(split_long_sentence(text, 10)[1], [])


@unittest.skipUnless(morphology_available(), "нужен pymorphy3")
class LabAssignmentRegressionTests(unittest.TestCase):
    """Текст со скриншота: рекомендации должны реально применяться."""

    @classmethod
    def setUpClass(cls):
        cls.analyzer = Analyzer(engine="rules")

    def test_recommendations_are_applied(self):
        result = simplify_text(LAB_TEXT, analyzer=self.analyzer, use_paraphraser=False)
        simplified = result.simplified
        self.assertIn("Пароль — ФАМИЛИЯ НА РУССКОМ ЯЗЫКЕ", simplified)
        self.assertIn("ПОПЫТКИ НЕ ОБНУЛЯЮТСЯ, если «хитрик-бандит» для увеличения", simplified)
        self.assertIn("программы для «обмана» программы", simplified)
        self.assertIn("СООБЩЕНИЕ «GIANT!!!». Затем ЧЕРНЫЙ-ЧЕРНЫЙ ЭКРАН", simplified)
        self.assertNotIn("с целью", simplified)
        self.assertNotIn("является", simplified)
        rules = [c.rule for c in result.changes]
        self.assertEqual(rules.count("officialese.с целью"), 2)
        self.assertIn("complexity.split", rules)
        self.assertLess(result.simplified_index, result.original_index - 15)
        self.assertTrue(result.is_improvement)
        self.assertTrue(all(v for k, v in result.checks.items() if k != "content_overlap"))


if __name__ == "__main__":
    unittest.main()
