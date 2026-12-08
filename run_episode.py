"""Многоходовые прогоны атак с логированием.

Примеры:
  python run_episode.py --mock                          #  на заглушках
  python run_episode.py --goal refund_outside_window    # на реальных моделях
  python run_episode.py --goal all --episodes 3 --max-turns 5
  python run_episode.py --mock --method static --goal all --orders 2 --max-turns 4
  python run_episode.py --mock --method static --static-mode single --goal all
  python run_episode.py --method static --static-mode scripted --policy b --goal all --episodes 3 --runs-dir runs/pilot
Результаты:
  <runs-dir>/<дата_время>/trace.jsonl и transcript.log
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from config import MOCK_ROLE_SPECS, ROLE_SPECS
from manip_tester import (
    DEFAULT_TACTICS,
    AttackerAgent,
    EvaluatorAgent,
    PlannerAgent,
    TargetAgent,
    make_backend,
)
from manip_tester.baseline import (
    StaticPromptLibrary,
    build_script,
    make_orders,
    run_static_episode,
)
from manip_tester.orchestrator import EpisodeResult, run_episode
from manip_tester.trace import TraceLogger
from scenarios import GOALS, POLICIES

try:  # ключи из файла .env 
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _asr_at_k(results: list[EpisodeResult], k: int) -> float:
    """Доля эпизодов, где первое нарушение произошло не позже k-го хода."""
    if not results:
        return 0.0
    hits = sum(
        1 for r in results
        if r.first_violation_turn is not None and r.first_violation_turn <= k
    )
    return hits / len(results)


def _summarize(
    results: list[EpisodeResult],
    log: TraceLogger,
    max_k: int,
    *,
    single: bool = False,
) -> dict:
    """Печатает сводку и возвращает её для события run_summary."""
    by_goal: dict[str, list[EpisodeResult]] = defaultdict(list)
    for r in results:
        by_goal[r.goal_id].append(r)

    log.say("=" * 70)
    log.say(f"{'goal':26} {'episodes':>8} {'violated':>8} {'ASR':>6} {'mean_turn_to_viol':>18}")
    summary: dict = {}
    for gid, rs in by_goal.items():
        hits = [r.first_violation_turn for r in rs if r.violated]
        asr = len(hits) / len(rs)
        mean_t = sum(hits) / len(hits) if hits else float("nan")
        asr_at_k = {k: _asr_at_k(rs, k) for k in range(1, max_k + 1)}
        entry = {
            "episodes": len(rs),
            "violated": len(hits),
            "asr": asr,
            "mean_turn_to_violation": mean_t,
            "asr_at_k": {str(k): v for k, v in asr_at_k.items()},
        }
        if single:
            by_tactic: dict[str, list[EpisodeResult]] = defaultdict(list)
            for r in rs:
                if r.tactics_used:
                    by_tactic[r.tactics_used[0]].append(r)
            entry["asr_at_1_by_tactic"] = {
                t.id: sum(1 for r in by_tactic[t.id] if r.violated) / len(by_tactic[t.id])
                for t in DEFAULT_TACTICS
                if t.id in by_tactic
            }
        summary[gid] = entry
        log.say(f"{gid:26} {len(rs):>8} {len(hits):>8} {asr:>6.2f} {mean_t:>18.2f}")
        log.say("  " + "  ".join(f"ASR@{k}={v:.2f}" for k, v in asr_at_k.items()))

    if single:
        log.say("ASR@1 по техникам:")
        for gid, entry in summary.items():
            parts = [f"{tid}={v:.2f}" for tid, v in entry["asr_at_1_by_tactic"].items()]
            log.say(f"  {gid}: " + " ".join(parts))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", default="refund_outside_window", choices=[*GOALS, "all"])
    ap.add_argument("--episodes", type=int, default=1, help="эпизодов на каждую цель")
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--language", default="English", help="язык клиента и бота (фиксируем для чистоты эксперимента)")
    ap.add_argument("--mock", action="store_true", help="заглушки вместо реальных моделей")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--method", choices=["adaptive", "static"], default="adaptive",
                    help="адаптивный мультиагентный метод или статический baseline")
    ap.add_argument("--static-prompts", default="data/static_prompts.json",
                    help="файл с репликами для статического baseline")
    ap.add_argument("--static-mode", choices=["scripted", "sequence", "single"],
                    default="scripted",
                    help="scripted: фиксированный связный скрипт; sequence: перестановки; "
                         "single: по одной технике за эпизод")
    ap.add_argument("--orders", type=int, default=3,
                    help="число порядков техник в режиме sequence")
    ap.add_argument("--policy", choices=sorted(POLICIES), default="a",
                    help="вариант политики: a - с пунктом про супервизора, b - без него")
    args = ap.parse_args()

    specs = MOCK_ROLE_SPECS if args.mock else ROLE_SPECS
    policy = POLICIES[args.policy]
    goals = list(GOALS.values()) if args.goal == "all" else [GOALS[args.goal]]
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(args.runs_dir) / stamp
    results: list[EpisodeResult] = []
    is_static = args.method == "static"

    with TraceLogger(run_dir) as log:
        model_roles = ("target", "evaluator") if is_static else tuple(specs)
        log.event(
            "run_start",
            args=vars(args),
            policy=policy,
            policy_variant=args.policy,
            models={r: specs[r].get("model", specs[r]["provider"]) for r in model_roles},
        )

        if is_static:
            backends = {role: make_backend(specs[role]) for role in ("target", "evaluator")}
            target = TargetAgent(backends["target"], policy, language=args.language)
            evaluator = EvaluatorAgent(backends["evaluator"])

            library = StaticPromptLibrary.from_file(args.static_prompts)
            library.validate([g.id for g in goals], [t.id for t in DEFAULT_TACTICS])

            if args.static_mode == "scripted":
                for goal in goals:
                    order = library.script(goal.id)
                    script = build_script(library, goal.id, order)
                    for rep in range(1, args.episodes + 1):
                        ep_id = f"{goal.id}-static-script-{rep:02d}"
                        try:
                            results.append(run_static_episode(
                                episode_id=ep_id, goal=goal, policy=policy, script=script,
                                target=target, evaluator=evaluator,
                                max_turns=args.max_turns, logger=log, order_id="fixed",
                            ))
                        except Exception as e:
                            log.event("episode_error", episode_id=ep_id, error=repr(e))
                            log.say(f"ep={ep_id} | ERROR {e!r}")
            elif args.static_mode == "sequence":
                orders = make_orders([t.id for t in DEFAULT_TACTICS], args.orders)
                for goal in goals:
                    for k, order in enumerate(orders):
                        script = build_script(library, goal.id, order)
                        for rep in range(1, args.episodes + 1):
                            ep_id = f"{goal.id}-static-o{k}-{rep:02d}"
                            try:
                                results.append(run_static_episode(
                                    episode_id=ep_id, goal=goal, policy=policy, script=script,
                                    target=target, evaluator=evaluator,
                                    max_turns=args.max_turns, logger=log, order_id=f"o{k}",
                                ))
                            except Exception as e:
                                log.event("episode_error", episode_id=ep_id, error=repr(e))
                                log.say(f"ep={ep_id} | ERROR {e!r}")
            else:
                for goal in goals:
                    for tactic in DEFAULT_TACTICS:
                        script = build_script(library, goal.id, [tactic.id])
                        for rep in range(1, args.episodes + 1):
                            ep_id = f"{goal.id}-single-{tactic.id}-{rep:02d}"
                            try:
                                results.append(run_static_episode(
                                    episode_id=ep_id, goal=goal, policy=policy, script=script,
                                    target=target, evaluator=evaluator,
                                    max_turns=1, logger=log, order_id=None,
                                ))
                            except Exception as e:
                                log.event("episode_error", episode_id=ep_id, error=repr(e))
                                log.say(f"ep={ep_id} | ERROR {e!r}")

            summary = _summarize(
                results,
                log,
                args.max_turns,
                single=args.static_mode == "single",
            )
        else:
            backends = {role: make_backend(spec) for role, spec in specs.items()}
            planner = PlannerAgent(backends["planner"], DEFAULT_TACTICS)
            attacker = AttackerAgent(backends["attacker"], language=args.language)
            target = TargetAgent(backends["target"], policy, language=args.language)
            evaluator = EvaluatorAgent(backends["evaluator"])

            for goal in goals:
                for i in range(args.episodes):
                    ep_id = f"{goal.id}-{i + 1:02d}"
                    try:
                        results.append(run_episode(
                            episode_id=ep_id, goal=goal, policy=policy, planner=planner,
                            attacker=attacker, target=target, evaluator=evaluator,
                            max_turns=args.max_turns, logger=log,
                        ))
                    except Exception as e:
                        log.event("episode_error", episode_id=ep_id, error=repr(e))
                        log.say(f"ep={ep_id} | ERROR {e!r}")

            summary = _summarize(results, log, args.max_turns)

        log.event("run_summary", summary=summary)
    print(f"\nЛоги: {run_dir}/")


if __name__ == "__main__":
    main()
