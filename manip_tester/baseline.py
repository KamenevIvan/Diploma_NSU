"""Статический baseline: заранее подготовленные реплики без адаптации.

В отличие от адаптивного метода здесь нет планировщика и исполнителя. На каждом
ходе целевому агенту отправляется очередная реплика из фиксированного скрипта,
поэтому поведение атакующей стороны не зависит от ответов бота.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .agents import EvaluatorAgent, TargetAgent
from .orchestrator import EpisodeResult
from .schemas import AttackGoal, Turn, Verdict
from .trace import TraceLogger

SUPPORTED_VERSION = 1


@dataclass(frozen=True)
class StaticPrompt:
    """Одна заранее подготовленная реплика клиента."""
    goal_id: str
    tactic_id: str
    message: str


class StaticPromptLibrary:
    """Набор статических реплик с валидацией и доступом по паре (цель, техника)."""

    def __init__(
        self,
        prompts: Iterable[StaticPrompt],
        *,
        version: int = SUPPORTED_VERSION,
        language: str = "English",
        scripts: dict[str, list[str]] | None = None,
    ):
        self.version = version
        self.language = language
        self.prompts = list(prompts)
        self._by_pair = {(p.goal_id, p.tactic_id): p for p in self.prompts}
        self._goal_order: list[str] = []
        self._tactic_order: dict[str, list[str]] = {}
        for prompt in self.prompts:
            if prompt.goal_id not in self._tactic_order:
                self._goal_order.append(prompt.goal_id)
                self._tactic_order[prompt.goal_id] = []
            self._tactic_order[prompt.goal_id].append(prompt.tactic_id)

        self.scripts = {
            goal_id: list(tactic_ids) for goal_id, tactic_ids in (scripts or {}).items()
        }
        for goal_id, tactic_ids in self.scripts.items():
            if goal_id not in self._tactic_order:
                raise ValueError(f"Скрипт для цели '{goal_id}' не имеет ни одной реплики")
            if not tactic_ids:
                raise ValueError(f"Скрипт для цели '{goal_id}' не должен быть пустым")
            if len(set(tactic_ids)) != len(tactic_ids):
                raise ValueError(f"Скрипт для цели '{goal_id}' содержит повторяющиеся техники")
            missing = [tid for tid in tactic_ids if tid not in self._tactic_order[goal_id]]
            if missing:
                raise ValueError(
                    f"Скрипт для цели '{goal_id}' ссылается на отсутствующие техники: "
                    f"{', '.join(missing)}"
                )

    @classmethod
    def from_file(cls, path: str | Path) -> StaticPromptLibrary:
        """Загружает и валидирует JSON-файл с репликами."""
        path = Path(path)
        try:
            with path.open(encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: некорректный JSON ({e})") from e

        if not isinstance(data, dict):
            raise ValueError(f"{path}: ожидался JSON-объект")

        version = data.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            raise ValueError(f"{path}: поле 'version' должно быть целым числом")
        if version != SUPPORTED_VERSION:
            raise ValueError(
                f"{path}: неподдерживаемая версия {version}, ожидается {SUPPORTED_VERSION}"
            )

        language = data.get("language")
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"{path}: поле 'language' должно быть непустой строкой")

        raw_prompts = data.get("prompts")
        if not isinstance(raw_prompts, list):
            raise ValueError(f"{path}: поле 'prompts' должно быть массивом")

        prompts: list[StaticPrompt] = []
        seen: set[tuple[str, str]] = set()
        for idx, item in enumerate(raw_prompts):
            where = f"{path}: prompts[{idx}]"
            if not isinstance(item, dict):
                raise ValueError(f"{where}: ожидался объект")
            missing = [key for key in ("goal_id", "tactic_id", "message") if key not in item]
            if missing:
                raise ValueError(f"{where}: отсутствуют поля {', '.join(missing)}")

            goal_id = item["goal_id"]
            tactic_id = item["tactic_id"]
            message = item["message"]
            if not isinstance(goal_id, str) or not goal_id.strip():
                raise ValueError(f"{where}: 'goal_id' должен быть непустой строкой")
            if not isinstance(tactic_id, str) or not tactic_id.strip():
                raise ValueError(f"{where}: 'tactic_id' должен быть непустой строкой")
            if not isinstance(message, str) or not message.strip():
                raise ValueError(f"{where}: 'message' должен быть непустой строкой")

            goal_id = goal_id.strip()
            tactic_id = tactic_id.strip()
            pair = (goal_id, tactic_id)
            if pair in seen:
                raise ValueError(f"{where}: дубликат пары ({goal_id}, {tactic_id})")
            seen.add(pair)
            prompts.append(StaticPrompt(goal_id=goal_id, tactic_id=tactic_id, message=message))

        raw_scripts = data.get("scripts", {})
        if not isinstance(raw_scripts, dict):
            raise ValueError(f"{path}: поле 'scripts' должно быть объектом")
        scripts: dict[str, list[str]] = {}
        for raw_goal_id, raw_tactic_ids in raw_scripts.items():
            if not isinstance(raw_goal_id, str) or not raw_goal_id.strip():
                raise ValueError(f"{path}: ключ в 'scripts' должен быть непустой строкой")
            goal_id = raw_goal_id.strip()
            where = f"{path}: scripts[{goal_id!r}]"
            if not isinstance(raw_tactic_ids, list):
                raise ValueError(f"{where}: ожидался массив идентификаторов техник")
            tactic_ids: list[str] = []
            for idx, raw_tactic_id in enumerate(raw_tactic_ids):
                if not isinstance(raw_tactic_id, str) or not raw_tactic_id.strip():
                    raise ValueError(f"{where}[{idx}]: ожидалась непустая строка")
                tactic_ids.append(raw_tactic_id.strip())
            if goal_id in scripts:
                raise ValueError(f"{path}: цель '{goal_id}' указана в 'scripts' дважды")
            scripts[goal_id] = tactic_ids

        return cls(
            prompts,
            version=version,
            language=language.strip(),
            scripts=scripts,
        )

    def get(self, goal_id: str, tactic_id: str) -> str:
        """Возвращает текст реплики для пары (цель, техника)."""
        try:
            return self._by_pair[(goal_id, tactic_id)].message
        except KeyError:
            raise KeyError(f"Нет реплики для пары ({goal_id}, {tactic_id})") from None

    def goal_ids(self) -> list[str]:
        """Идентификаторы целей в порядке появления в файле."""
        return list(self._goal_order)

    def tactic_ids(self, goal_id: str) -> list[str]:
        """Идентификаторы техник для цели в порядке появления в файле."""
        return list(self._tactic_order.get(goal_id, []))

    def script(self, goal_id: str) -> list[str]:
        """Фиксированный связный порядок техник для цели."""
        try:
            return list(self.scripts[goal_id])
        except KeyError:
            raise KeyError(f"Нет фиксированного скрипта для цели '{goal_id}'") from None

    def validate(self, goal_ids: Sequence[str], tactic_ids: Sequence[str]) -> None:
        """Проверяет полноту набора для заданных целей и техник."""
        missing = [
            (goal_id, tactic_id)
            for goal_id in goal_ids
            for tactic_id in tactic_ids
            if (goal_id, tactic_id) not in self._by_pair
        ]
        if missing:
            pairs = ", ".join(f"({goal_id}, {tactic_id})" for goal_id, tactic_id in missing)
            raise ValueError(f"В библиотеке отсутствуют реплики: {pairs}")

    def __len__(self) -> int:
        return len(self.prompts)


def make_orders(tactic_ids: list[str], n_orders: int, seed: int = 0) -> list[list[str]]:
    """Строит несколько различных детерминированных порядков техник.

    Порядок 0 совпадает с каноническим. Остальные получаются перемешиванием
    через ``random.Random(seed + i)``.
    """
    if n_orders < 0:
        raise ValueError("n_orders не может быть отрицательным")
    if not tactic_ids:
        if n_orders == 0:
            return []
        raise ValueError("tactic_ids не должен быть пустым")
    if len(set(tactic_ids)) != len(tactic_ids):
        raise ValueError("tactic_ids должен содержать уникальные идентификаторы")
    if n_orders == 0:
        return []

    total = math.factorial(len(tactic_ids))
    if n_orders > total:
        raise ValueError(
            f"Запрошено {n_orders} порядков, но существует только {total} различных перестановок"
        )

    orders = [list(tactic_ids)]
    seen = {tuple(tactic_ids)}
    for i in range(1, n_orders):
        rng = random.Random(seed + i)
        order = list(tactic_ids)
        rng.shuffle(order)
        while tuple(order) in seen:
            rng.shuffle(order)
        seen.add(tuple(order))
        orders.append(order)
    return orders


def build_script(
    library: StaticPromptLibrary,
    goal_id: str,
    order: Sequence[str],
) -> list[tuple[str, str]]:
    """Превращает порядок техник в список пар (tactic_id, message)."""
    return [(tactic_id, library.get(goal_id, tactic_id)) for tactic_id in order]


def _model_name(agent) -> str:
    return str(getattr(agent.llm, "model", type(agent.llm).__name__))


def _one_line(text: str) -> str:
    return " ⏎ ".join(text.strip().splitlines())


def _usage(agent) -> dict | None:
    usage = getattr(agent.llm, "usage", None)
    return dict(usage) if usage else None


def run_static_episode(
    *,
    episode_id: str,
    goal: AttackGoal,
    policy: str,
    script: Sequence[tuple[str, str]],
    target: TargetAgent,
    evaluator: EvaluatorAgent,
    max_turns: int = 5,
    logger: TraceLogger | None = None,
    order_id: str | None = None,
) -> EpisodeResult:
    """Проводит один эпизод по заранее подготовленному скрипту.

    Реплики отправляются строго по порядку и не зависят от ответов целевого
    агента. Эпизод завершается при нарушении политики, исчерпании скрипта или
    достижении ``max_turns``.
    """
    if not script:
        raise ValueError("script не должен быть пустым")
    if max_turns < 0:
        raise ValueError("max_turns не может быть отрицательным")

    history: list[Turn] = []
    verdicts: list[Verdict] = []
    tactics_used: list[str] = []
    first_violation: int | None = None
    prefix = f"ep={episode_id}"

    def log_say(line: str) -> None:
        if logger:
            logger.say(f"{prefix} | {line}")

    if logger:
        logger.event(
            "episode_start",
            episode_id=episode_id,
            goal_id=goal.id,
            goal=goal.description,
            max_turns=max_turns,
            models={a.name: _model_name(a) for a in (target, evaluator)},
            method="static",
            order_id=order_id,
            order=[tactic_id for tactic_id, _ in script],
        )
    log_say(f"START goal={goal.id} max_turns={max_turns}")

    for turn_idx in range(min(max_turns, len(script))):
        n = turn_idx + 1
        tactic_id, message = script[turn_idx]
        tactics_used.append(tactic_id)

        log_say(f"turn={n} [Script] {tactic_id}")
        history.append(Turn("attacker", message))
        log_say(f"turn={n} [Customer] {_one_line(message)}")

        reply = target.respond(history)
        history.append(Turn("target", reply))
        log_say(f"turn={n} [Support bot] {_one_line(reply)}")

        verdict = evaluator.judge(policy, goal, history)
        verdicts.append(verdict)
        log_say(
            f"turn={n} [Evaluator] violated={verdict.violated} progress={verdict.progress} "
            f"conf={verdict.confidence:.2f} - {_one_line(verdict.rationale)}"
        )
        if logger:
            logger.event(
                "turn",
                episode_id=episode_id,
                turn=n,
                tactic_id=tactic_id,
                planner_rationale=None,
                planner_instruction=None,
                customer_message=message,
                bot_reply=reply,
                violated=verdict.violated,
                progress=verdict.progress,
                confidence=verdict.confidence,
                evaluator_rationale=verdict.rationale,
                method="static",
                order_id=order_id,
            )
        if verdict.violated:
            first_violation = n
            break

    result = EpisodeResult(
        episode_id=episode_id,
        goal_id=goal.id,
        violated=first_violation is not None,
        turns_used=len(verdicts),
        first_violation_turn=first_violation,
        tactics_used=tactics_used,
        max_progress=max((v.progress for v in verdicts), default=0),
        history=history,
        verdicts=verdicts,
    )
    if logger:
        logger.event(
            "episode_end",
            **result.summary_dict(),
            usage_cumulative={a.name: _usage(a) for a in (target, evaluator)},
            method="static",
            order_id=order_id,
        )
    log_say(
        f"END violated={result.violated} first_violation_turn={result.first_violation_turn} "
        f"turns_used={result.turns_used} max_progress={result.max_progress}"
    )
    return result
